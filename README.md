# Projeto116 — Pipeline MLOps com PySpark, Databricks e GitHub Actions

<p align="justify">O Projeto116 implementa um pipeline de Machine Learning para classificação de sobrevivência de passageiros do Titanic, utilizando PySpark, Databricks Workspace e práticas de MLOps. O projeto automatiza as etapas de preparação dos dados, geração de dados sintéticos, treinamento do modelo, avaliação de qualidade, controle de versões e promoção do modelo candidato.</p>

<p align="justify">O principal objetivo é demonstrar como estruturar um fluxo de treinamento com critérios objetivos de qualidade, evitando que um modelo com desempenho inferior substitua automaticamente a versão campeã. Para isso, o pipeline utiliza um Quality Gate baseado na métrica ROC-AUC e um mecanismo de rollback que registra as tentativas de promoção rejeitadas.</p>

<p align="justify">A arquitetura separa as responsabilidades de execução: o GitHub Actions é utilizado para testes automatizados e orquestração do processo, enquanto o Databricks Workspace é o ambiente responsável pela execução do pipeline PySpark. Dessa forma, o processamento distribuído não depende de uma instalação local de Java ou Spark.</p>

## 1. Arquitetura do projeto

<p align="justify">O fluxo começa com a validação do código e dos arquivos de configuração no GitHub Actions. Após essa etapa, o workflow pode acionar um Databricks Job, que executa o notebook responsável por carregar a configuração e iniciar o pipeline de treinamento.</p>

<p align="justify">Dentro do Databricks, os dados são carregados, separados em conjuntos de treinamento e teste e submetidos à geração sintética configurada. Em seguida, o pipeline realiza o pré-processamento, treina uma Regressão Logística e calcula a métrica ROC-AUC.</p>

<p align="justify">O Quality Gate compara o resultado do candidato com os limites definidos no arquivo de configuração e com o desempenho anteriormente registrado. Se os critérios forem atendidos, o candidato é promovido. Caso contrário, o pipeline registra um evento de rollback e encerra a execução com falha.</p>

### 1.1. Fluxo de execução

```text
GitHub Repository
       |
       v
GitHub Actions
       |
       +---------------------------+
       |                           |
       v                           v
Instalação de dependências     Testes automatizados
       |                           |
       +-------------+-------------+
                     |
                     v
              Databricks Jobs API
                     |
                     v
             Databricks Workspace
                     |
                     v
              run_notebook.py
                     |
                     v
              config_loader.py
                     |
                     v
              pipeline_spark.py
                     |
          +----------+----------+
          |                     |
          v                     v
    Leitura dos dados     Dados sintéticos
          |                     |
          +----------+----------+
                     |
                     v
             Pré-processamento
                     |
                     v
             Treinamento PySpark
                     |
                     v
               Avaliação
                     |
                     v
                ROC-AUC
                     |
                     v
               Quality Gate
                     |
             +-------+-------+
             |               |
             v               v
         Aprovado         Reprovado
             |               |
             v               v
       Promover modelo    Rollback
             |               |
             v               v
       Persistência      Histórico
```

## 2. Estrutura de arquivos

<p align="justify">A organização do repositório separa configurações, código-fonte, testes, scripts auxiliares e arquivos utilizados na integração com o Databricks.</p>

```text
Projeto116/
│
├── config.yaml
├── data/
│   └── titanic.csv
│
├── Makefile
├── README.md
│
├── pyspark_mlops/
│   ├── config/
│   │   └── databricks_job.json
│   │
│   ├── config.yaml
│   ├── data/
│   │   └── train.csv
│   │
│   ├── Makefile
│   ├── requirements.txt
│   │
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config_loader.py
│   │   ├── pipeline_spark.py
│   │   ├── run_notebook.py
│   │   └── synthetic_spark.py
│   │
│   └── tests/
│       └── test_config.py
│
└── scripts/
    ├── fetch_databricks_error.py
    └── gh_actions_setup.py
```

### 2.1. Descrição dos arquivos

<p align="justify"><b>config.yaml:</b> arquivo de configuração localizado na raiz do repositório, mantido no projeto original. A configuração específica do pipeline PySpark está em <code>pyspark_mlops/config.yaml</code>.</p>

<p align="justify"><b>pyspark_mlops/config.yaml:</b> concentra os parâmetros de treinamento, dados, geração sintética, Quality Gate, implantação e persistência.</p>

<p align="justify"><b>pyspark_mlops/config/databricks_job.json:</b> define a estrutura do Databricks Job, incluindo a tarefa <code>train_gate_deploy</code>, o caminho do notebook e os parâmetros utilizados na execução.</p>

<p align="justify"><b>pyspark_mlops/src/config_loader.py:</b> carrega o YAML e converte os dicionários em objetos <code>SimpleNamespace</code>, permitindo acessar as configurações por atributos.</p>

<p align="justify"><b>pyspark_mlops/src/pipeline_spark.py:</b> implementa o pipeline de treinamento, pré-processamento, avaliação, Quality Gate, persistência e registro do modelo.</p>

<p align="justify"><b>pyspark_mlops/src/run_notebook.py:</b> funciona como ponto de entrada no Databricks Workspace. Recupera o parâmetro <code>config_path</code> por meio de widgets e chama a função <code>run()</code> do pipeline.</p>

<p align="justify"><b>pyspark_mlops/src/synthetic_spark.py:</b> implementa a expansão determinística dos dados de treinamento, utilizando funções hash e ruído controlado para gerar variações numéricas.</p>

<p align="justify"><b>pyspark_mlops/tests/test_config.py:</b> contém testes automatizados para verificar o carregamento e algumas restrições da configuração.</p>

<p align="justify"><b>scripts/gh_actions_setup.py:</b> automatiza a configuração de variáveis e secrets no GitHub Actions, utilizando a API do GitHub e criptografia de secrets.</p>

<p align="justify"><b>scripts/fetch_databricks_error.py:</b> consulta a API REST do Databricks para recuperar informações de execuções, tarefas e resultados de Jobs.</p>

<p align="justify"><b>Makefile:</b> disponibiliza comandos para configuração do ambiente de automação, disparo de workflows, inspeção de logs e limpeza de artefatos.</p>

## 3. Tecnologias utilizadas

| Tecnologia | Responsabilidade |
|---|---|
| Python | Linguagem principal |
| PySpark | Processamento e treinamento distribuído |
| Databricks Workspace | Ambiente de execução do pipeline |
| Databricks Jobs API | Orquestração das execuções |
| MLflow | Rastreamento e registro de modelos |
| Unity Catalog | Registro e governança dos modelos |
| GitHub Actions | Integração e entrega contínuas |
| GitHub CLI | Disparo e acompanhamento de workflows |
| PyYAML | Leitura das configurações YAML |
| pytest | Testes automatizados |
| scikit-learn | Pipeline alternativo de treinamento, quando aplicável |
| pandas | Manipulação de dados no fallback |

## 4. Configuração do pipeline

<p align="justify">O pipeline utiliza um arquivo YAML para separar as decisões de configuração da implementação do código. Dessa maneira, os parâmetros podem ser alterados sem modificar diretamente as funções de treinamento.</p>

### 4.1. Configuração do projeto e dos dados

```yaml
project:
  name: "titanic-pyspark-mlops"
  model_name: "workspace.default.titanic_champion"

data:
  raw_csv: "data/train.csv"
  target_col: "Survived"
  test_fraction: 0.2
  seed: 42
  features:
    numeric: ["Age", "Fare", "SibSp", "Parch"]
    categorical: ["Sex", "Embarked", "Pclass"]
```

<p align="justify">A variável <code>raw_csv</code> define o arquivo de entrada, enquanto <code>target_col</code> identifica a variável que será prevista. O conjunto de dados é dividido em treinamento e teste, utilizando uma semente fixa para tornar a divisão reproduzível.</p>

### 4.2. Geração de dados sintéticos

```yaml
synthetic_data:
  enabled: true
  scale_factor: 50
  noise_age_std: 2.5
  noise_fare_ratio: 0.08
  seed: 42
  output_format: "parquet"
  output_path: "artifacts/synthetic_train"
```

<p align="justify">A geração sintética é aplicada exclusivamente ao conjunto de treinamento. O parâmetro <code>scale_factor</code> define quantas cópias de cada registro serão produzidas. As colunas Age e Fare recebem perturbações controladas pelos parâmetros de ruído.</p>

<p align="justify">A implementação utiliza funções hash e a transformação Box-Muller para gerar variações determinísticas. Com a mesma entrada e a mesma semente, o processo mantém a reprodutibilidade das variações geradas.</p>

### 4.3. Configuração do modelo

```yaml
model:
  max_iter: 80
  reg_param: 0.01
  elastic_net_param: 0.0
```

<p align="justify">O modelo principal é uma Regressão Logística implementada com PySpark ML. Os parâmetros controlam o número máximo de iterações, a regularização e a combinação entre regularização L1 e L2.</p>

### 4.4. Quality Gate

```yaml
quality_gate:
  metric: "areaUnderROC"
  min_score: 0.72
  max_regression: 0.02
  champion_metric_file: "artifacts/champion_metric.json"
  rollback_log_file: "artifacts/rollback_history.jsonl"
```

<p align="justify">O Quality Gate utiliza a métrica ROC-AUC para avaliar o modelo candidato. A promoção depende de duas condições: o resultado precisa atingir o desempenho mínimo e não pode apresentar uma regressão superior ao limite permitido em relação ao modelo anteriormente registrado.</p>

<p align="justify">Quando ainda não existe uma métrica de referência, o primeiro candidato é avaliado pelo limite mínimo. Nas execuções seguintes, o resultado também é comparado com a métrica do campeão anterior.</p>

### 4.5. Persistência e implantação

```yaml
deployment:
  artifact_dir: "artifacts/champion_model"
  dry_run: false

persistence:
  local_dir: "artifacts/persistence"
  predictions_path: "artifacts/predictions/titanic_predictions.parquet"
  champion_blob: "champion_metric.json"
  rollback_blob: "rollback_history.jsonl"
  inference_input_path: ""
```

<p align="justify">A seção de implantação define o diretório do artefato do modelo e a opção <code>dry_run</code>. A seção de persistência organiza os caminhos utilizados para armazenar a métrica do campeão, o histórico de rollback e as predições.</p>

<p align="justify">Os caminhos efetivos de armazenamento dependem do ambiente de execução e das variáveis de ambiente utilizadas pelo pipeline. No Databricks, o código também contém mecanismos para direcionar artefatos a um Unity Catalog Volume.</p>

## 5. Implementação do pipeline

### 5.1. Carregamento da configuração

<p align="justify">O módulo <code>config_loader.py</code> utiliza PyYAML para carregar o arquivo de configuração. A função <code>_to_ns()</code> converte estruturas aninhadas em objetos <code>SimpleNamespace</code>.</p>

<p align="justify">Isso permite utilizar expressões como <code>cfg.data.target_col</code> e <code>cfg.model.max_iter</code>, mantendo o código organizado e desacoplado dos valores de configuração.</p>

### 5.2. Preparação dos dados

<p align="justify">O pipeline carrega os dados CSV e converte a variável-alvo para o tipo numérico. Quando o arquivo configurado não é encontrado, existe um conjunto reduzido de registros alternativos definido no código.</p>

<p align="justify">Em seguida, os dados são separados em treinamento e teste por meio de <code>randomSplit()</code>, utilizando a proporção e a semente definidas no YAML.</p>

### 5.3. Pré-processamento

<p align="justify">As variáveis numéricas são tratadas com imputação pela mediana. As variáveis categóricas passam por indexação com <code>StringIndexer</code> e codificação one-hot com <code>OneHotEncoder</code>.</p>

<p align="justify">Após essas transformações, o <code>VectorAssembler</code> combina as variáveis em um vetor de características, utilizado como entrada pela Regressão Logística.</p>

### 5.4. Treinamento e avaliação

<p align="justify">O modelo é treinado utilizando o conjunto de treinamento preparado. A avaliação é realizada sobre o conjunto de teste com <code>BinaryClassificationEvaluator</code>, utilizando a métrica definida em <code>quality_gate.metric</code>.</p>

<p align="justify">O código também possui um caminho alternativo baseado em pandas e scikit-learn para determinadas condições de indisponibilidade do PySpark ML. Esse fallback não substitui o ambiente principal de execução: o objetivo arquitetural do projeto continua sendo executar o pipeline no Databricks Workspace.</p>

## 6. Quality Gate e mecanismo de rollback

<p align="justify">O Quality Gate impede a promoção automática de modelos que não atendam aos critérios de qualidade definidos na configuração. O mecanismo considera o desempenho mínimo e a regressão máxima permitida em relação ao campeão anterior.</p>

A lógica de aprovação pode ser representada por:

```text
passed_min = score >= min_score

passed_reg = (
    champion_score is None
    or score >= champion_score - max_regression
)

promotion = passed_min and passed_reg
```

<p align="justify">Quando as duas condições são verdadeiras, o pipeline promove o candidato e atualiza a métrica do campeão. Quando alguma condição falha, o pipeline registra um evento de rollback com a métrica do candidato, a métrica anterior e o motivo da rejeição.</p>

### 6.1. Artefatos de controle

| Artefato | Finalidade |
|---|---|
| `champion_metric.json` | Armazena a métrica do modelo promovido |
| `rollback_history.jsonl` | Mantém o histórico de candidatos rejeitados |
| `champion_model/` | Diretório do artefato do modelo campeão |
| `predictions/` | Armazena os resultados de inferência |

<p align="justify">O histórico de rollback permite acompanhar as decisões do Quality Gate e identificar execuções que não atenderam aos critérios de promoção.</p>

## 7. Integração com Databricks

<p align="justify">O Databricks Workspace é o ambiente de execução do pipeline PySpark. O arquivo <code>pyspark_mlops/config/databricks_job.json</code> descreve uma tarefa chamada <code>train_gate_deploy</code>, associada ao notebook <code>run_notebook.py</code>.</p>

A configuração fornecida utiliza:

```json
{
  "name": "titanic-pyspark-mlops-job",
  "max_concurrent_runs": 1,
  "tasks": [
    {
      "task_key": "train_gate_deploy",
      "notebook_task": {
        "notebook_path": "/Workspace/Projeto116/pyspark_mlops/src/run_notebook",
        "source": "WORKSPACE",
        "base_parameters": {
          "config_path": "/Workspace/Projeto116/pyspark_mlops/config.yaml"
        }
      },
      "environment_key": "default"
    }
  ]
}
```

<p align="justify">O notebook recupera o parâmetro <code>config_path</code> por meio de um widget do Databricks e chama a função <code>run()</code> do módulo de treinamento.</p>

<p align="justify">Os caminhos configurados no Job precisam corresponder aos caminhos reais dos arquivos no Workspace. Caso o projeto seja armazenado em outra pasta, os caminhos do notebook e do YAML devem ser ajustados.</p>

### 7.1. Preparação do Workspace

<p align="justify">Antes de executar o Job, é necessário disponibilizar no Workspace os arquivos do projeto e garantir que o caminho configurado em <code>databricks_job.json</code> corresponda à localização real do notebook.</p>

A estrutura esperada pelos caminhos atualmente configurados é:

```text
/Workspace/Projeto116/
└── pyspark_mlops/
    ├── config.yaml
    ├── config/
    │   └── databricks_job.json
    ├── data/
    │   └── train.csv
    └── src/
        ├── config_loader.py
        ├── pipeline_spark.py
        ├── run_notebook.py
        └── synthetic_spark.py
```
Instale a Databricks CLI
```bash
curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh
```

Execute no terminal:
```bash
DATABRICKS_WS="/Workspace/Projeto116/pyspark_mlops"

databricks workspace mkdirs "$DATABRICKS_WS/src"
databricks workspace import-dir pyspark_mlops/src "$DATABRICKS_WS/src" --overwrite
databricks workspace import "$DATABRICKS_WS/config.yaml" \
  --file pyspark_mlops/config.yaml \
  --format AUTO \
  --overwrite
```

## 8. Configuração do GitHub Actions

<p align="justify">O GitHub Actions é responsável pela integração contínua e pela orquestração das execuções. Ele não deve iniciar uma sessão Spark local para executar o treinamento. A execução do pipeline deve ocorrer no Databricks Workspace, por meio de um Databricks Job.</p>

### 8.1. Secrets

<p align="justify">No repositório GitHub, acesse <code>Settings → Secrets and variables → Actions → Secrets</code>. Caso o workflow utilize o ambiente <code>databricks-prod</code>, configure os secrets também nesse ambiente.</p>

| Secret | Exemplo |
|---|---|
| `DATABRICKS_HOST` | `https://dbc-<workspace-id>.cloud.databricks.com` |
| `DATABRICKS_TOKEN` | `dapi...` |

<p align="justify">O token deve possuir as permissões necessárias para acessar e executar os Jobs no Workspace.</p>

### 8.2. Variables

<p align="justify">Configure as variáveis em <code>Settings → Secrets and variables → Actions → Variables</code> ou no ambiente correspondente.</p>

| Variable | Exemplo |
|---|---|
| `DATABRICKS_MODEL_NAME` | `catalog_mlops.titanic_prod.titanic_champion_v1` |
| `DATABRICKS_SCRIPT_PATH` | `/Workspace/Projeto116/pyspark_mlops/src/run_notebook` |
| `DATABRICKS_ENDPOINT_NAME` | `titanic-champion-serving` |
| `DATABRICKS_WAREHOUSE_ID` | `c48b91e207f3a65d` |
| `DATABRICKS_CONFIG_PATH` | `/Workspace/Projeto116/pyspark_mlops/config.yaml` |
| `TITANIC_REGISTER_UC` | `true` |

<p align="justify">O valor de <code>DATABRICKS_SCRIPT_PATH</code> deve ser o caminho real do notebook no Workspace. O valor de <code>DATABRICKS_CONFIG_PATH</code> deve apontar para o YAML existente nesse ambiente.</p>

<p align="justify">O <code>DATABRICKS_WAREHOUSE_ID</code> identifica um SQL Warehouse. Ele não representa o identificador de um cluster Spark nem substitui a configuração de compute do Databricks Job.</p>

<p align="justify">A variável <code>DATABRICKS_ENDPOINT_NAME</code> pode ser reservada para uma etapa futura de Model Serving. A estrutura apresentada não contém um script de implantação de endpoint, portanto a configuração dessa variável, isoladamente, não cria nem atualiza um endpoint.</p>

## 9. Execução e operação

### 9.1. Clonar o repositório

```bash
git clone https://github.com/rodfloripa/Projeto116.git
cd Projeto116
```

### 9.2. Executar os testes automatizados

```bash
(
  cd pyspark_mlops

  python3 -m venv .venv
  source .venv/bin/activate

  pip install --upgrade pip
  pip install -r requirements.txt

  PYTHONPATH=. pytest -q
)
```

<p align="justify">Essa etapa cria um ambiente Python isolado, instala as dependências e executa os testes automatizados. O treinamento PySpark não é executado localmente: permanece sob responsabilidade do Databricks Workspace.</p>

### 9.3. Disparar o workflow pelo GitHub CLI

Listar os workflows disponíveis:

```bash
gh workflow list -R SEU_USUARIO/Projeto116
```

Disparar o workflow:

```bash
gh workflow run titanic-pyspark-mlops.yml \
  -R SEU_USUARIO/Projeto116 \
  -f wait_for_completion=true
```

Executar a verificação rápida do projeto, caso o alvo `smoke` esteja definido no `Makefile` da raiz:

```bash
make smoke
```

### 9.4. Acompanhar a execução

Listar as últimas execuções:

```bash
gh run list \
  -R SEU_USUARIO/Projeto116 \
  --workflow=titanic-pyspark-mlops.yml \
  -L 5
```

Acompanhar uma execução específica:

```bash
gh run watch RUN_ID \
  -R SEU_USUARIO/Projeto116 \
  --exit-status
```

Consultar somente os trechos dos logs que apresentam falhas:

```bash
gh run view RUN_ID \
  -R SEU_USUARIO/Projeto116 \
  --log-failed
```

<p align="justify">Substitua <code>RUN_ID</code> pelo identificador da execução obtido com o comando <code>gh run list</code>.</p>

### 9.5. Consultar erros do Databricks

<p align="justify">Para consultar os detalhes das execuções no Databricks, configure as variáveis de ambiente necessárias para autenticação na API REST.</p>

```bash
export DATABRICKS_HOST="https://dbc-<workspace-id>.cloud.databricks.com"
export DATABRICKS_TOKEN="dapi..."
```

<p align="justify">A partir da raiz do repositório, execute:</p>

```bash
python3 scripts/fetch_databricks_error.py
```

<p align="justify">O script utiliza as credenciais configuradas para consultar informações das execuções do Databricks e auxiliar na identificação de falhas nas tarefas do Job.</p>
```

<p align="justify">O script consulta a lista de execuções, recupera os detalhes da execução mais recente e procura a tarefa <code>train_gate_deploy</code> para obter informações adicionais sobre sua saída.</p>

## 10. Registro de modelos no Unity Catalog

<p align="justify">O pipeline possui suporte ao registro de modelos no MLflow com Unity Catalog. A função <code>run()</code> aceita os parâmetros <code>register_model</code>, <code>model_name</code> e <code>warehouse_id</code>.</p>

<p align="justify">Quando o registro é solicitado e o modelo PySpark foi treinado, o código configura o tracking URI e o registry URI, inicia uma execução MLflow, registra a métrica e utiliza <code>mlflow.spark.log_model()</code> para registrar o modelo.</p>

<p align="justify">O nome do modelo pode ser informado por parâmetro ou pela variável de ambiente <code>DATABRICKS_MODEL_NAME</code>. O registro depende das permissões necessárias no Unity Catalog e da disponibilidade do MLflow no ambiente.</p>

<p align="justify">É importante observar que o notebook atualmente apresentado chama <code>run(cfg_path)</code> sem ativar explicitamente <code>register_model=True</code>. Portanto, o suporte ao registro existe na função do pipeline, mas o notebook precisa ser configurado para solicitar essa operação quando ela fizer parte do fluxo de execução.</p>

## 11. Testes automatizados

<p align="justify">O projeto contém um teste de configuração em <code>tests/test_config.py</code>. Ele verifica se o YAML pode ser carregado e se os parâmetros de geração sintética e regressão possuem valores válidos.</p>

```python
from src.config_loader import load_config


def test_config_loads():
    cfg = load_config()

    assert cfg.synthetic_data.scale_factor >= 1
    assert cfg.quality_gate.max_regression >= 0
```

<p align="justify">O teste não executa o treinamento, não inicia uma sessão Spark e não valida a promoção de um modelo. Sua responsabilidade é verificar condições básicas da configuração.</p>

## 12. Considerações sobre a arquitetura

<p align="justify">A separação entre GitHub Actions e Databricks permite que cada ambiente execute as tarefas para as quais foi projetado. O GitHub Actions valida o código e controla o fluxo de integração, enquanto o Databricks disponibiliza o ambiente de processamento para o pipeline PySpark.</p>

<p align="justify">A configuração centralizada em YAML facilita a manutenção dos parâmetros, enquanto a geração sintética determinística contribui para a reprodutibilidade dos experimentos.</p>

<p align="justify">O Quality Gate acrescenta uma camada de controle à promoção dos modelos, evitando que um candidato seja aceito apenas por ter sido treinado com sucesso. A comparação com o campeão anterior permite controlar regressões de desempenho.</p>

<p align="justify">O registro no MLflow e no Unity Catalog complementa a arquitetura com rastreabilidade e governança dos modelos, desde que a etapa de registro seja habilitada no ponto de entrada do notebook e as permissões estejam corretamente configuradas.</p>

## 13. Conclusão

<p align="justify">O Projeto116 demonstra uma arquitetura de MLOps para classificação com PySpark e Databricks, integrando configuração declarativa, geração de dados sintéticos, treinamento, avaliação e controle de promoção de modelos.</p>

<p align="justify">A utilização do GitHub Actions para integração e orquestração, em conjunto com o Databricks Workspace para execução do pipeline, estabelece uma separação clara entre automação de código e processamento de Machine Learning.</p>

<p align="justify">O Quality Gate e o mecanismo de rollback tornam o processo de promoção mais controlado, enquanto a integração com MLflow e Unity Catalog oferece suporte à rastreabilidade e ao gerenciamento dos modelos.</p>
