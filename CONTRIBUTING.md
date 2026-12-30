# Contributing to HRfunc

First off, thanks for taking the time to contribute! 🎉  
This document outlines the process and guidelines for contributing to **HRfunc**.

---

## 🛠 Ways to Contribute
- Report bugs
- Suggest new features or improvements
- Improve documentation
- Submit pull requests with bug fixes or new features
- Share examples or tutorials

---

## ⚙️ Development Setup
1. Fork the repo and clone your fork:
   ```bash
   git clone https://github.com/dennys246/hrfunc.git
   cd hrfunc
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -e .
   pip install pytest pytest-asyncio ruff
   ```

3. Run the test suite to make sure everything works:
   ```bash
   pytest
   ```

---

## 📋 Code Style
- Follow [PEP8](https://peps.python.org/pep-0008/) conventions.
- Check the files you changed with [ruff](https://docs.astral.sh/ruff/):
  ```bash
  ruff check path/to/changed_file.py
  ```
- Please don't reformat code you aren't otherwise changing.

---

## 🧪 Testing
Write unit tests for new functionality in the `tests/` folder.

Ensure existing tests pass before submitting:
  ```bash
  python -m pytest -q
  ```

Good to know:
- `tests/test_estimation.py` and `tests/test_localization.py` run a real estimation on the sample data when imported.
- GUI tests are the `tests/test_gui_*.py` files.

---

## 🔀 Pull Request Process
1. Create a new branch:
   ```bash
   git checkout -b feat/my-new-feature   # or fix/, refactor/, chore/, docs/
   ```
2. Commit changes with clear messages:
   ```bash
   git commit -m "feat: my new feature"
   ```
3. Push to your fork and open a Pull Request.
4. Describe the change, why it’s useful, and reference related issues.

---

## 📖 Documentation
- Update `README.md` if your changes affect usage.
- Project rules, for people and coding agents alike, are in [AGENTS.md](AGENTS.md).
- Maintainers: see [docs/internal/releasing.md](docs/internal/releasing.md).

---

## 🤝 Community Guidelines
- Be respectful and constructive.
- Ask questions — contributions aren’t just code!
- Check open issues before creating new ones.

---

## 📜 License
By contributing, you agree that your contributions will be licensed under the [BSD-3 License](LICENSE).
