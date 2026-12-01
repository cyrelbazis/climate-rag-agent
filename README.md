# climate-rag-agent

An agentic RAG assistant that answers climate questions from IPCC reports and official French
climate statistics, with page-level citations.

> Work in progress. See the [roadmap](#roadmap).

## Quickstart

```bash
make install
cp .env.example .env   # then add your MISTRAL_API_KEY
make check
```

## Roadmap

- [ ] Ingestion: PDF parsing, chunking, embeddings, vector index
- [ ] Simple RAG with citations
- [ ] Agentic RAG (tool-calling loop)
- [ ] Evaluation on a golden set
- [ ] REST API and Docker image

## License

MIT. The indexed documents belong to their publishers (IPCC, SDES / I4CE) and are not
redistributed in this repository.
