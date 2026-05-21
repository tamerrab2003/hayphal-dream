# Contributing to Hyphal-Dream

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/your-username/hyphal-dream.git`
3. Install in dev mode: `pip install -e ".[all]"`
4. Run tests: `pytest tests/`

## Development Workflow

1. Create a branch: `git checkout -b feature/your-feature`
2. Make changes
3. Run tests: `pytest tests/test_all.py`
4. Commit: `git commit -m "feat: your feature"`
5. Push: `git push origin feature/your-feature`
6. Open Pull Request

## Code Style

- Follow PEP 8
- Use type hints
- Add docstrings
- Keep functions focused

## Testing

All new features must include tests. Run the full suite:
```bash
pytest tests/test_all.py -v
```

## Areas Needing Help

- [ ] Real model weight integration testing
- [ ] Memory Palace population with large datasets
- [ ] CUDA kernel optimization for sparse operations
- [ ] ComfyUI node testing
- [ ] Documentation improvements
- [ ] Benchmarking on different GPUs
