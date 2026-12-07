# Hub de previsões: CS2 Major Singapore 2026

Interface Streamlit do modelo de previsão. Lê os snapshots em `data/predictions/`
(append-only, ver `CONTRACTS.md`). Sem snapshots reais, mostra dados de exemplo
(Team A a Team H) com um aviso visível.

## Como rodar

A partir da raiz do repositório:

```
.venv/Scripts/streamlit run app/Home.py --theme.base dark
```

O tema escuro está em `app/.streamlit/config.toml`. O Streamlit só lê esse arquivo quando o
diretório de trabalho é `app/`, então, a partir da raiz, use a flag `--theme.base dark` (acima).
Para usar o arquivo, rode de dentro de `app/`:

```
cd app
../.venv/Scripts/streamlit run Home.py
```

Não é preciso instalar o pacote `cs2pred`: o hub só lê parquet e, para a configuração de
quartas, `config/bracket.yaml` (opcional).

## Páginas

- `Home.py`: visão geral da cadeia de modelos e último snapshot.
- `pages/1_Chaveamento.py`: chave de 8 times (QF, SF, final, 3º lugar), tabela ordenável e
  evolução de P(título) por snapshot, anotada com o gatilho.
- `pages/2_Times.py`, `3_Simulador_de_veto.py`, `4_Ao_vivo.py`, `5_Confronto.py`,
  `6_Modelo.py`: placeholders em construção.

## Dados

- `app/data.py` é a única camada que lê arquivos. Caminhos são relativos à raiz do repo.
- `bracket_*.parquet` (todos os snapshots concatenados): `bracket_history()`,
  `latest_bracket()`.
- `series_*.parquet` (o mais recente): `latest_series()`.
- `config/bracket.yaml` (opcional): chave `quarterfinals`, com quatro pares `[time, time]`
  (IDs HLTV ou nomes). Sem o arquivo, as quartas seguem a ordem alfabética dos nomes.
- Nomes de times vêm de `data/processed/matches.parquet` quando existe.
- Leituras são cacheadas com `st.cache_data` (TTL de 60 s).

## Testes

```
.venv/Scripts/python -m pytest tests/app -q
```
