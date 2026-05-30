---
name: "python-venv"
description: "Automatically manages Python virtual environment. Invoke when running Python files to ensure proper venv setup and avoid environment conflicts."
---

# Python Virtual Environment Manager

This skill ensures that Python files are always executed within a properly configured virtual environment.

## Behavior

When running Python files, this skill will:

1. **Check for existing virtual environment** (`.venv` in project root)
2. **Create virtual environment if not exists** using `python -m venv .venv`
3. **Activate the virtual environment** before running Python
4. **Install dependencies** from `requirements.txt` or `pyproject.toml` if available

## Workflow

```
运行 Python 文件
       ↓
检查 .venv 是否存在？
       ↓
   ┌───┴───┐
   否      是
   ↓       ↓
创建 venv  使用现有 venv
   ↓       ↓
安装依赖 ←──┘
   ↓
运行 Python 文件
```

## Implementation Details

### Step 1: Check Virtual Environment

Look for `.venv` directory in the project root (where `.trae` folder is located or current working directory).

### Step 2: Create Virtual Environment (if needed)

```bash
python -m venv .venv
```

### Step 3: Install Dependencies

After creating venv, check for:
- `requirements.txt` → `pip install -r requirements.txt`
- `pyproject.toml` → `pip install -e .` (if it's a package)

### Step 4: Run Python with Virtual Environment

**Windows (PowerShell):**
```bash
.\.venv\Scripts\python.exe <script.py>
```

**Linux/macOS:**
```bash
./.venv/bin/python <script.py>
```

## Why Virtual Environment?

### 知识点：Python 虚拟环境

**是什么？**
为每个项目创建独立的 Python 环境，隔离包依赖。

**为什么？**
避免不同项目之间的依赖冲突。

**追问**：为什么会产生冲突？
- 项目 A 需要 `numpy==1.20`
- 项目 B 需要 `numpy==1.24`
- 全局只能安装一个版本 → 冲突
- 虚拟环境让每个项目有自己的 `site-packages`

## Best Practices

1. **Always use virtual environment** for Python projects
2. **Never commit `.venv` folder** to version control (add to `.gitignore`)
3. **Pin dependencies** in `requirements.txt` using `pip freeze > requirements.txt`
4. **Use `.venv` naming** (hidden directory, standard convention)

## Example Usage

When user wants to run a Python file:

```bash
# Instead of:
python script.py

# Use (Windows):
.\.venv\Scripts\python.exe script.py

# Or let this skill handle it automatically
```
