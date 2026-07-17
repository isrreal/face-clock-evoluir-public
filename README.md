# Face Clock Evoluir

[![CI](https://github.com/isrreal/face-clock-evoluir/actions/workflows/ci.yml/badge.svg)](https://github.com/isrreal/face-clock-evoluir/actions/workflows/ci.yml)

Sistema de registro de ponto com biometria facial, geofencing e classificação de atestados por deep learning.

![Arquitetura do sistema](docs/architecture.svg)

---

## Stack Tecnológica

| Camada | Tecnologia | Papel |
| :--- | :--- | :--- |
| **Backend** | `Python 3.10+` / `FastAPI` | API com handlers sync (threadpool) e async (event loop), escolhidos pelo perfil da carga |
| **Banco de Dados** | `PostgreSQL 15` + `pgvector` | Persistência relacional + busca vetorial KNN de embeddings |
| **Migrações** | `Alembic` | Controle de schema incremental |
| **Reconhecimento Facial** | `InsightFace` (`buffalo_l`) | Extração de embeddings faciais de 512 dimensões |
| **Processamento de Imagem** | `OpenCV` | Decodificação e conversão de espaço de cor |
| **Deep Learning** | `PyTorch` + `torchvision` | Classificador de atestados via EfficientNet-B0 |
| **OCR** | `pytesseract` | Extração de texto como sinal complementar |
| **Microsserviço ML** | `FastAPI` + `httpx` | Inferência de atestados isolada do backend (`ml-api`) |
| **Frontend** | `HTML5 / CSS / JS` | Interface via WebRTC + Geolocation API |
| **Contêineres** | `Docker Compose` + `Makefile` | Orquestração de banco, backend, ML e notebooks |
| **Acesso Remoto** | `Cloudflare Tunnel` (`cloudflared`) | URL pública com HTTPS automático, sem abrir portas no roteador (habilita câmera/GPS no mobile) |

---

## Modelo de Concorrência: sync vs. async

O FastAPI executa os dois tipos de handler de formas distintas, e o projeto explora isso **deliberadamente** — cada rota é `def` ou `async def` conforme a natureza do trabalho que realiza:

- **`def` (sync)** → o Starlette despacha o handler para um **threadpool** (AnyIO), fora do event loop. Código bloqueante ali não trava o servidor: ocupa apenas uma thread do pool.
- **`async def`** → o handler roda **dentro do event loop**. Qualquer chamada bloqueante ali congela *todas* as requisições concorrentes — por isso só é usado quando o caminho inteiro é awaitável.

| Handler | Rotas | Motivo técnico |
| :--- | :--- | :--- |
| `def` → threadpool | `clock` (batida), `auth`, `users` (CRUD), `admin`, `banco_horas`, `totem`, `setup` | Trabalho **bloqueante**: SQLAlchemy síncrono, inferência InsightFace (CPU-bound), `bcrypt` (custo computacional proposital) |
| `async def` → event loop | `atestado` (classificação), uploads de biometria e foto | **I/O awaitável puro**: `httpx.AsyncClient` para o `ml-api` e `await UploadFile.read()` — a thread não fica presa esperando rede/disco |

A regra de decisão é: *se o handler toca banco, CPU ou qualquer biblioteca síncrona, ele é `def`; `async def` só quando cada operação de I/O do caminho tem versão `await`*. Misturar os dois (ex.: sessão SQLAlchemy síncrona dentro de `async def`) seria o pior dos mundos — bloquearia o event loop sem ganhar nada em troca.

---

## Reconhecimento Facial e Embeddings

O sistema usa o modelo `buffalo_l` do InsightFace para gerar embeddings faciais normalizados de **512 dimensões**. Cada vetor extraído é um ponto no espaço $\mathbb{R}^{512}$ com norma unitária, o que permite comparar dois rostos via **similaridade de cosseno** diretamente pelo produto escalar:

$$
\text{similarity}(u, v) = u \cdot v = \sum_{i=1}^{512} u_i v_i
$$

Como ambos os vetores são normalizados, o produto escalar equivale ao cosseno do ângulo entre eles — sem necessidade de divisão explícita pela norma. O limiar de aceitação é `FACE_MATCH_THRESHOLD = 0.5` (equivalente a ~60° de abertura angular).

### Múltiplos embeddings por usuário

Cada usuário pode ter **vários embeddings** cadastrados (tabela `face_embeddings`), capturando variações de iluminação, ângulo e aparência. No cadastro, cada amostra é filtrada pela **qualidade real do detector** (`det_score`): apenas faces com `det_score >= 0.65` são aceitas — abaixo disso a face tende a estar desfocada, ocluída ou em pose extrema.

### Verificação multi-frame (1:1)

A batida de ponto envia **múltiplos frames** da câmera, não uma foto única. A verificação constrói uma matriz de similaridade completa entre os frames capturados e os embeddings cadastrados:

```
frames da sessão (N)          embeddings do usuário (M)
        │                              │
        ▼                              ▼
  normalização L2                normalização L2
        │                              │
        └────────► np.dot(C, S.T) ◄────┘
                       │
                       ▼
        matriz de similaridade (N × M)
                       │
                       ▼
        max por frame (axis=1)  →  melhor match de cada frame
                       │
                       ▼
        mediana dos máximos     →  confiança da sessão
                       │
        ├── confiança >= 0.5  →  ACEITO
        └── confiança <  0.5  →  RECUSADO
```

A agregação **mediana-dos-máximos** é robusta a outliers: um frame tremido ou mal iluminado não derruba (nem infla) a decisão da sessão.

### Identificação no totem (1:N)

No modo totem, o usuário não está autenticado — o sistema identifica **quem** está na frente da câmera. A busca usa **KNN por distância de cosseno no pgvector** (`cosine_distance`), executada diretamente no PostgreSQL, com deduplicação para manter a melhor similaridade por usuário. Se a melhor candidata ficar abaixo do threshold, a identificação é recusada.

### Liveness e anti-replay

- **Liveness:** se o desvio-padrão dos embeddings da sessão for ínfimo (`< 0.015`) ou a distância média entre frames consecutivos for quase nula (`< 0.02`), a captura é rejeitada como imagem estática (foto de foto).
- **Anti-replay:** o SHA-256 do conjunto de frames é cacheado; uma requisição com frames idênticos a uma batida recente é rejeitada.

### Auto-aprendizado

Quando uma batida é aceita com confiança `>= 0.8` (`FACE_AUTO_UPDATE_THRESHOLD`), o sistema adiciona um novo embedding da sessão ao cadastro do usuário — o modelo biométrico "envelhece" junto com o funcionário, sem recadastramento manual.

---

## Classificador de Atestados (PyTorch / EfficientNet-B0)

O módulo `ml/` (raiz do projeto) contém um pipeline completo de fine-tuning para classificar imagens de documentos médicos (atestado / não-atestado). A inferência roda em um **microsserviço separado** (`app/ml_service`, contêiner `ml-api`), consumido pelo backend via `httpx` — isolando as dependências pesadas de PyTorch da API principal.

### Arquitetura do modelo

`AtestadoClassifier` é uma EfficientNet-B0 pré-treinada no ImageNet (`IMAGENET1K_V1`) com fine-tuning seletivo:

```
EfficientNet-B0
├── features[0..6]   →  congelados (pesos ImageNet mantidos)
├── features[7]      →  desbloqueado para gradientes  (lr = 1e-4)
├── features[8]      →  desbloqueado para gradientes  (lr = 1e-4)
└── classifier
    ├── Dropout(0.3)
    └── Linear(1280 → num_classes)  (lr = 3e-4)
```

O backbone tem ~5.3 M parâmetros, dos quais apenas os dos dois últimos blocos de features e o classificador são treináveis por padrão. O método `unfreeze_from(block)` permite descongelar blocos adicionais progressivamente.

### Pipeline de treinamento

O script `ml/pipelines/train_model.py` suporta três modos:

| Modo | Descrição |
| :--- | :--- |
| `normal` | Train/val splits fixos com `WeightedRandomSampler` |
| `cross_validation` | Stratified K-Fold (padrão: 10 folds) |
| `bayes` | Otimização de hiperparâmetros via Optuna (TPE sampler) |

```bash
# Via Docker (profile de treino)
make train

# Ou diretamente
python -m ml.pipelines.train_model normal
python -m ml.pipelines.train_model cross_validation --folds 10
python -m ml.pipelines.train_model bayes --trials 30 --bayes-epochs 10
```

### Configuração de treinamento (`MLConfig`)

| Parâmetro | Valor |
| :--- | :--- |
| Dispositivo | CUDA se disponível, senão CPU |
| Batch size | 32 |
| Epochs | 100 (com early stopping, patience=20) |
| LR classificador | 3e-4 |
| LR backbone (features[7-8]) | 1e-4 |
| Weight decay | 1e-4 |
| Label smoothing | 0.1 |
| Scheduler | `CosineAnnealingWarmRestarts` (T₀=10, T_mult=2) |
| Mixed Precision | AMP habilitado com CUDA |
| Gradient clipping | norma máxima 1.0 |

### Augmentações de treino

```python
Resize(256) → RandomCrop(224)
RandomRotation(±15°)
RandomPerspective(distortion=0.3, p=0.4)
RandomAffine(translate=5%, scale=0.9–1.1, shear=5°)
ColorJitter(brightness=0.4, contrast=0.4, saturation=0.1)
RandomGrayscale(p=0.2)
GaussianBlur(kernel=3, p=0.3)
RandomHorizontalFlip(p=0.3)
Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

### Decisão final (CNN + OCR)

Na inferência, a predição da CNN pode ser complementada por OCR (`pytesseract`). A função `decide_with_ocr` combina a confiança da CNN (threshold `0.88`) com sinais textuais extraídos do documento para produzir a decisão final, com rastreabilidade da fonte (`cnn_only`, `ocr_override`, etc.).

### Amostragem contínua para re-treino

Cada decisão do RH no dashboard realimenta o dataset (`dataset_service.py`): o documento é copiado para a pasta de treino (`external_data/train` em dev; volume `ml_dataset` em produção, extraível via `docker cp`), com conversão PDF→PNG e idempotência por flag (`added_to_dataset`).

O rótulo segue uma regra de **concordância assimétrica** para não envenenar o dataset:

| Admin | ML disse | Rótulo gravado |
| :--- | :--- | :--- |
| aprovou | atestado | `atestado` |
| aprovou | não-atestado | `atestado` — *hard positive*, o mais valioso |
| rejeitou | não-atestado | `nao_atestado` — concordância dupla |
| rejeitou | atestado | **nenhum** — rejeição pode ser de negócio (datas/prazo) sobre um atestado real |

---

## Segurança

- Autenticação por **JWT** em todas as rotas protegidas, com validação de `JWT_SECRET`/`JWT_ALGORITHM` no startup e claims tipados via enum
- **Revogação de tokens** persistida no PostgreSQL (tabela `revoked_tokens`) — logout sobrevive a restart, sem blacklist em memória
- Senhas com **bcrypt** (passlib) e reset via token de uso único (`password_reset_tokens`)
- **Totem autenticado por API key** com **provisionamento por PIN**: a chave-mestra nunca é servida na página pública — o dispositivo a obtém uma única vez via `POST /totem/activate` (PIN de manutenção + lockout anti-força-bruta) e a persiste localmente
- **Nenhuma rota de batida sem credencial**: a identidade vem do JWT (`/clock/punch/individual`) ou da chave de dispositivo (`/clock/punch/totem`) — nunca de um `user_id` informado no payload
- **Anti-replay** de frames biométricos e **liveness check** contra foto de foto
- Controle de acesso a documentos anexados (proteção contra **IDOR**) e deduplicação de atestados por hash único do documento
- Embeddings faciais tratados como dados sensíveis (LGPD): não são reversíveis e não expõem a imagem original
- **First-run setup:** com a base vazia, a rota `/setup` permite criar o primeiro administrador; depois disso, é desativada automaticamente

---

## Geofencing (Haversine)

$$
d = 2r \arcsin\left(\sqrt{\sin^2\!\left(\frac{\Delta\phi}{2}\right) + \cos\phi_1\cos\phi_2\sin^2\!\left(\frac{\Delta\lambda}{2}\right)}\right)
$$

A validação de localização é feita no serviço `location_service.py` usando a fórmula de Haversine, com validação prévia de coordenadas e verificação de perímetro elíptico.

---

## Modelo de Dados

![Diagrama ER](docs/er-diagram.svg)

10 tabelas: `users` no centro com cinco relações `1:N` em `ON DELETE CASCADE` (`time_records`, `face_embeddings`, `atestados`, `password_reset_tokens`, `movimentacoes_banco`); `movimentacoes_banco` também referencia `atestados` opcionalmente (`SET NULL` — a movimentação sobrevive à exclusão do atestado). Quatro tabelas independentes (sem FK) servem à aplicação: `totens`, `revoked_tokens`, `periodos_letivos` e `dias_excecao_letivo`. Fonte da verdade: `app/models/*.py`.

---

## Estrutura do Projeto

```
Face-Clock-Evoluir/
│
├── app/
│   ├── api/
│   │   └── routes/
│   │       ├── admin.py          # Gestão administrativa
│   │       ├── atestado.py       # Upload e consulta de atestados
│   │       ├── auth.py           # Login, logout, reset de senha
│   │       ├── banco_horas.py    # Banco de horas
│   │       ├── clock.py          # Registro de ponto: identify/totem, punch/totem, punch/individual
│   │       ├── me.py             # Perfil do usuário autenticado
│   │       ├── setup.py          # First-run: criação do primeiro admin
│   │       ├── totem.py          # Autenticação de dispositivo totem (API key + PIN)
│   │       └── users.py          # CRUD de usuários
│   │
│   ├── auth/
│   │   ├── dependencies.py       # FastAPI Depends de autenticação
│   │   ├── email.py              # Envio de e-mails (SMTP)
│   │   ├── exceptions.py         # Exceções de autenticação
│   │   ├── jwt.py                # Geração/validação de tokens JWT (claims via enum)
│   │   ├── passwords.py          # bcrypt hash/verify
│   │   ├── schemas.py            # Pydantic schemas de auth
│   │   └── service.py            # Lógica de autenticação
│   │
│   ├── core/
│   │   ├── config.py             # Settings e thresholds (match, auto-update, ML)
│   │   ├── database.py           # Engine + session SQLAlchemy
│   │   ├── exception_handlers.py # Handlers globais de erro
│   │   └── logging.py            # Configuração de logging
│   │
│   ├── exceptions/
│   │   ├── face_detection.py     # FaceDetectionError e subtipos
│   │   ├── location.py           # LocationError
│   │   └── user.py               # UserError
│   │
│   ├── frontend/
│   │   ├── totem.html            # Interface do totem (WebRTC + GPS)
│   │   ├── dashboard.html        # Dashboard do gestor
│   │   ├── funcionarios.html     # Listagem de funcionários
│   │   ├── atestado.html         # Envio e consulta de atestados
│   │   ├── banco-de-horas.html   # Visualização de banco de horas
│   │   ├── meu-perfil.html       # Perfil e cadastro de face
│   │   ├── login.html            # Tela de login
│   │   ├── post-login.html       # Redirecionamento pós-login
│   │   ├── reset-password.html   # Redefinição de senha
│   │   ├── setup.html            # First-run: criação do primeiro admin
│   │   ├── utils.js              # Funções JS compartilhadas
│   │   └── stylesheet/           # Um CSS por tela (extraídos dos HTMLs)
│   │
│   ├── ml_service/
│   │   └── main.py               # Microsserviço de inferência ML (FastAPI, porta 8001)
│   │
│   ├── models/
│   │   ├── _base.py              # Base declarativa
│   │   ├── enums.py              # NivelAcesso, TipoPonto, MetodoPonto, AtestadoStatus...
│   │   ├── user.py               # User, TimeRecord, FaceEmbedding (pgvector),
│   │   │                         #   PasswordResetToken, RevokedToken
│   │   ├── atestado.py           # Atestado
│   │   ├── movimentacao.py       # MovimentacaoBanco (banco de horas)
│   │   ├── calendario.py         # PeriodoLetivo, DiaExcecaoLetivo
│   │   └── totem.py              # Totem (API key hash + coordenadas)
│   │
│   ├── repositories/
│   │   └── user_repository.py    # Queries de usuário + KNN pgvector (cosine_distance)
│   │
│   ├── schemas/
│   │   ├── user_schema.py
│   │   ├── clock_schema.py
│   │   ├── atestado_schema.py
│   │   ├── banco_horas_schema.py
│   │   └── totem_schema.py
│   │
│   ├── services/
│   │   ├── face_service.py       # InsightFace: detecção e extração de embeddings
│   │   ├── embedding_service.py  # Filtro de qualidade (det_score) e merge de embeddings
│   │   ├── clock_service.py      # Batida: matching multi-frame, liveness, anti-replay
│   │   ├── ponto_fsm.py          # Máquina de estados dos tipos de ponto
│   │   ├── atestado_service.py   # Lógica de atestados + chamada ao ml-api (httpx)
│   │   ├── calendario_service.py # Períodos letivos e dias de exceção
│   │   ├── dataset_service.py    # Amostragem p/ re-treino (rótulo por concordância admin+ML)
│   │   ├── photo_upload.py       # Upload e validação de fotos
│   │   └── location_service.py   # Geofencing (Haversine)
│   │
│   ├── utils/
│   │   └── utils_functions.py
│   │
│   └── main.py                   # Entrypoint FastAPI (routers sob /api/v1)
│
├── ml/                           # Pipeline de ML (atestados) — fora do app
│   ├── config.py                 # MLConfig (hiperparâmetros, paths, device)
│   ├── transforms.py             # Augmentações torchvision (train/val)
│   ├── model_manager.py          # Carregamento/versionamento do modelo
│   ├── models/atestado_classifier.py    # EfficientNet-B0 fine-tuning
│   ├── datasets/atestado_dataset.py     # Dataset customizado
│   ├── training/engine.py               # train_epoch / validate_epoch
│   ├── pipelines/train_model.py         # CLI: normal / cross_validation / bayes
│   ├── inference/predictor.py           # Inferência em imagem individual
│   ├── ocr/atestado_ocr.py              # OCR pytesseract + decisão híbrida
│   ├── evaluation/evaluate_model.py     # Avaliação com métricas
│   ├── notebooks/                       # Experimentos em Jupyter
│   └── data/                            # Datasets train/test (ImageFolder)
│
├── alembic/                      # Migrações de banco
│   └── versions/
│
├── data/uploads/                 # Persistência local (ignorada pelo Git)
│   ├── atestados/                # Documentos enviados
│   └── profile_photos/           # Fotos de perfil
│
├── scripts/
│   └── manage_users.py           # CLI de gestão de usuários (inclui reset de senha manual)
│
├── requirements/                 # Dependências por ambiente e serviço
│   ├── base.txt                  # Dependências compartilhadas da API
│   ├── dev.txt                   # Testes, lint e formatação
│   ├── prod.txt                  # API em produção
│   ├── ml.txt                    # Treinamento local
│   ├── ml-docker.txt             # Treinamento na imagem PyTorch
│   ├── ml-api.txt                # Inferência local
│   └── ml-api-docker.txt         # Inferência na imagem PyTorch
│
├── tests/
│   ├── conftest.py
│   ├── test_auth.py
│   ├── test_admin.py
│   ├── test_me.py
│   ├── test_setup.py
│   ├── test_banco_horas.py
│   ├── test_clock_punch.py       # Batida via /punch/individual (JWT) + regressões de auth
│   ├── test_atestado_route.py
│   ├── test_location.py
│   ├── test_totem_activate.py    # Provisionamento do totem + regressão do vazamento da chave
│   ├── test_dataset_service.py   # Rótulos de re-treino (concordância) e cópia idempotente
│   └── test_add_user_script.py
│
├── docker-compose.yml            # db, backend, ml, ml-api, ml-notebook, cloudflared (profile tunnel)
├── docker-compose.prod.yml       # Deploy: imagens nomeadas, sem bind-mount, túnel por token
├── docker/                       # Imagens dos serviços
│   ├── backend.Dockerfile        # Backend
│   ├── ml-training.Dockerfile    # Treino
│   └── ml-inference.Dockerfile   # Microsserviço de inferência
├── entrypoint.sh                 # Servidor (dev/prod) ou repassa comando via exec "$@"
├── Makefile                      # up, down, migrate, test, train, notebook...
├── README-deploy.md              # Runbook de entrega (tarball offline + Cloudflare Tunnel)
├── alembic.ini
├── .env.example                  # Modelo documentado de configuração
└── .env                          # Configuração real (fora do git)
```

---

## Fluxo de Registro de Ponto

```
Usuário (browser)                      Totem (quiosque)
    │ POST /clock/punch/individual         │ POST /clock/punch/totem
    │ Authorization: Bearer <JWT>          │ X-Totem-Key: <chave provisionada>
    └──────────────┬───────────────────────┘
                   ▼
[1] Autenticação (não existe batida sem credencial)
        browser: JWT → user_id extraído do token (verificação 1:1)
        totem:   API key de dispositivo + identificação 1:N via pgvector KNN
[2] Base64 decode dos frames → bytes
[3] Anti-replay: SHA-256 do conjunto de frames vs. cache recente
[4] FaceService.extract_embedding() por frame
        InsightFace buffalo_l → vetores float32[512]
[5] Liveness: variância e movimento entre frames
[6] Matching: matriz de similaridade (frames × embeddings cadastrados)
        confiança = mediana dos máximos por frame
        confiança >= 0.5 → face_ok
[7] LocationService.validate()
        Haversine(coords_user, coords_referência)
        dentro do perímetro → location_ok
[8] PontoFSM.resolve() → tipo da batida (entrada/saída/intervalo)
        valida transição de estado permitida
[9] Persistência: time_record + banco de horas
        confiança >= 0.8 → novo embedding adicionado (auto-aprendizado)
```

---

## Como Executar

```bash
# 1. Subir banco, backend e microsserviço de ML
make up            # docker compose up -d db backend ml-api

# 2. Aplicar migrações
make migrate

# 3. Rodar os testes
make test

# 4. Treinar o classificador de atestados (profile de treino)
make train

# Alternativa sem Docker (desenvolvimento):
uvicorn app.main:app --reload
python -m ml.pipelines.train_model normal
```

No primeiro acesso com a base vazia, o sistema apresenta a tela de **setup** (`setup.html`) para criação do primeiro administrador.

### Teste no celular (URL pública temporária)

Câmera e geolocalização exigem HTTPS fora de `localhost`. O profile `tunnel` sobe um
Cloudflare Tunnel efêmero com HTTPS automático, sem domínio nem porta aberta:

```bash
docker compose --profile tunnel up -d
docker compose logs cloudflared 2>&1 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

A URL gerada muda a cada restart do container — é só para teste.

### Deploy em produção

O processo completo de entrega (build das imagens, tarball offline, configuração do
servidor, túnel nomeado com URL fixa e primeiro uso) está documentado em
**[README-deploy.md](README-deploy.md)**, com o `docker-compose.prod.yml` e o
`.env.example` como artefatos de apoio.
