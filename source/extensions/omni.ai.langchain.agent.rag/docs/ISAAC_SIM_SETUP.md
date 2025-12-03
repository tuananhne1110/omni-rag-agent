# 🚀 Setup Extension trong Isaac Sim

Hướng dẫn build và cài đặt extension để chạy trong Isaac Sim.

## 📋 Tổng Quan

Extension sau khi build sẽ được đặt trong:
```
E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag\
```

Để chạy trong Isaac Sim, bạn cần:
1. Build extension
2. Copy extension vào Isaac Sim extensions folder
3. Hoặc point Isaac Sim đến build folder

## 🔨 Bước 1: Build Extension

### Option A: Build toàn bộ project (Recommended)

```bash
# Trong thư mục kit-usd-agents
cd E:\kit-usd-agents

# Build release only
repo.bat build --release

# Hoặc build cả debug và release (default)
repo.bat build
```

### Option B: Stage Extension (Python-only, không cần build C++)

Extension này là Python-only, chỉ cần stage files:

```bash
# Stage extension (copy files vào build folder)
cd E:\kit-usd-agents
repo.bat build --stage-only --release

# Hoặc generate + stage
repo.bat build --generate
```

**Lưu ý:** Python-only extensions không có MSBuild target, nên không thể dùng `--target`. Chỉ cần stage files là đủ.

### Verify Build

Sau khi build, kiểm tra extension đã được tạo:

```bash
# Kiểm tra extension folder
dir E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag

# Nên thấy:
# - config/
# - data/
# - docs/
# - omni/
# - extension.toml (trong config/)
```

## 📦 Bước 2: Cài Đặt vào Isaac Sim

### Option A: Copy Extension vào Isaac Sim (Recommended)

1. **Tìm Isaac Sim Extensions Folder:**

   Isaac Sim thường có extensions folder tại:
   ```
   C:\Users\<YourUser>\Documents\Isaac\<Version>\exts\
   ```
   
   Hoặc trong Isaac Sim installation:
   ```
   <IsaacSimInstallPath>\exts\
   ```

2. **Copy Extension:**

   ```powershell
   # Copy toàn bộ extension folder
   xcopy /E /I /Y `
     "E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag" `
     "C:\Users\<YourUser>\Documents\Isaac\<Version>\exts\omni.ai.langchain.agent.rag"
   ```

3. **Verify:**

   ```powershell
   # Kiểm tra extension đã được copy
   dir "C:\Users\<YourUser>\Documents\Isaac\<Version>\exts\omni.ai.langchain.agent.rag"
   ```

### Option B: Symlink (Development - Recommended)

Nếu bạn đang phát triển extension, dùng symlink để không cần copy mỗi lần build:

```powershell
# Tạo symlink (chạy PowerShell as Administrator)
New-Item -ItemType SymbolicLink `
  -Path "C:\Users\<YourUser>\Documents\Isaac\<Version>\exts\omni.ai.langchain.agent.rag" `
  -Target "E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag"
```

**Lợi ích:**
- ✅ Không cần copy mỗi lần build
- ✅ Thay đổi code tự động reflect
- ✅ Tiết kiệm disk space

### Option C: Point Isaac Sim đến Build Folder

Cấu hình Isaac Sim để load extensions từ build folder:

1. **Tạo/Edit Isaac Sim config:**

   Tạo file `kit-extension-search-paths.json` trong Isaac Sim config folder:
   ```json
   {
     "extension_search_paths": [
       "E:/kit-usd-agents/_build/windows-x86_64/release/exts"
     ]
   }
   ```

2. **Hoặc set environment variable:**

   ```powershell
   # Set extension search path
   $env:OMNI_EXTENSION_SEARCH_PATHS = "E:\kit-usd-agents\_build\windows-x86_64\release\exts"
   ```

## ✅ Bước 3: Verify Extension trong Isaac Sim

### 1. Start Isaac Sim

```powershell
# Start Isaac Sim
# Extension sẽ tự động load khi Isaac Sim starts
```

### 2. Check Extension Logs

Trong Isaac Sim console/logs, tìm:

```
[INFO] NVIDIA RAG Agent Extension starting up...
[INFO] ✓ NVIDIA RAG Agent Extension loaded successfully
```

### 3. Check Extension trong UI

1. Mở **Window → Extensions**
2. Tìm "NVIDIA RAG Agent" hoặc "omni.ai.langchain.agent.rag"
3. Verify extension đã được enable

### 4. Test Extension

```python
# Trong Isaac Sim Python console
from omni.ai.langchain.agent.rag import RAGIngestorTool

ingestor = RAGIngestorTool()
result = ingestor.invoke({"action": "list_collections"})
print(result)
```

## 🔧 Troubleshooting

### Extension không load

**Problem:** Extension không xuất hiện trong Isaac Sim

**Solutions:**
1. **Check extension folder structure:**
   ```powershell
   # Verify structure
   dir E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag
   # Nên có: config/, data/, docs/, omni/
   ```

2. **Check extension.toml:**
   ```powershell
   # Verify config file exists
   type E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag\config\extension.toml
   ```

3. **Check dependencies:**
   - Verify `omni.ai.langchain.core` extension có trong Isaac Sim
   - Check Isaac Sim logs cho dependency errors

4. **Check Python dependencies:**
   ```powershell
   # Trong Isaac Sim Python console
   import nvidia_rag
   # Nếu lỗi, cần install nvidia_rag vào Isaac Sim Python environment
   ```

### nvidia_rag not found

**Problem:** `ModuleNotFoundError: No module named 'nvidia_rag'`

**Solutions:**

1. **Install nvidia_rag vào Isaac Sim Python:**

   ```powershell
   # Tìm Isaac Sim Python
   # Thường tại: <IsaacSimPath>\python.exe
   
   # Install nvidia_rag
   <IsaacSimPath>\python.exe -m pip install nvidia_rag
   ```

2. **Hoặc add to extension dependencies:**

   Update `extension.toml`:
   ```toml
   [[python.module]]
   name = "nvidia_rag"
   pip = "nvidia_rag"
   ```

### Extension load nhưng không hoạt động

**Problem:** Extension load nhưng tools không work

**Solutions:**

1. **Check environment variables:**
   ```powershell
   # Set required env vars trước khi start Isaac Sim
   $env:NVIDIA_API_KEY = "nvapi-..."
   $env:APP_VECTORSTORE_URL = "http://localhost:19530"
   ```

2. **Check vector database:**
   ```powershell
   # Verify Milvus/Elasticsearch đang chạy
   curl http://localhost:19530
   ```

3. **Check extension logs:**
   - Xem Isaac Sim logs cho errors
   - Check extension startup logs

## 🔄 Development Workflow

### Quick Rebuild & Reload

1. **Edit code:**
   ```powershell
   # Edit files trong source/extensions/omni.ai.langchain.agent.rag/
   ```

2. **Rebuild:**
   ```powershell
   cd E:\kit-usd-agents
   # Python-only extension, chỉ cần stage files
   repo.bat build --stage-only --release
   
   # Hoặc generate + stage
   repo.bat build --generate
   ```

3. **Reload trong Isaac Sim:**
   - **Option A:** Restart Isaac Sim
   - **Option B:** Reload extension (nếu Isaac Sim hỗ trợ)
   - **Option C:** Dùng symlink (tự động reload)

### Hot Reload (Development)

Nếu dùng symlink, code changes sẽ tự động reflect:

1. Edit code trong `source/extensions/omni.ai.langchain.agent.rag/`
2. Rebuild extension
3. Extension trong Isaac Sim tự động update (nếu Isaac Sim hỗ trợ hot reload)

## 📝 Checklist

### Before First Use

- [ ] Extension đã được build (`_build/windows-x86_64/release/exts/omni.ai.langchain.agent.rag/` exists)
- [ ] Extension đã được copy/symlink vào Isaac Sim extensions folder
- [ ] `nvidia_rag` đã được install vào Isaac Sim Python environment
- [ ] Environment variables đã được set (`NVIDIA_API_KEY`, `APP_VECTORSTORE_URL`)
- [ ] Vector database đang chạy (Milvus/Elasticsearch)

### After Isaac Sim Starts

- [ ] Extension logs xuất hiện trong Isaac Sim console
- [ ] Extension visible trong Window → Extensions
- [ ] Can import: `from omni.ai.langchain.agent.rag import RAGIngestorTool`
- [ ] Tools work: `RAGIngestorTool().invoke({"action": "list_collections"})`

## 🎯 Quick Reference

### Build Commands

```powershell
# Build release (toàn bộ project - recommended)
cd E:\kit-usd-agents
repo.bat build --release

# Stage extension only (Python-only, không cần build C++)
repo.bat build --stage-only --release

# Generate projects + stage (nếu chưa generate)
repo.bat build --generate
```

**Lưu ý:** Extension này là Python-only, không có C++ code nên không có MSBuild target. Chỉ cần stage files là đủ.

### Copy Commands

```powershell
# Copy extension
xcopy /E /I /Y `
  "E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag" `
  "C:\Users\<YourUser>\Documents\Isaac\<Version>\exts\omni.ai.langchain.agent.rag"

# Create symlink (Admin required)
New-Item -ItemType SymbolicLink `
  -Path "C:\Users\<YourUser>\Documents\Isaac\<Version>\exts\omni.ai.langchain.agent.rag" `
  -Target "E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag"
```

### Verify Commands

```powershell
# Check extension structure
dir E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag

# Check config
type E:\kit-usd-agents\_build\windows-x86_64\release\exts\omni.ai.langchain.agent.rag\config\extension.toml
```

## 📚 Related Documentation

- [MODELS_AND_STARTUP.md](MODELS_AND_STARTUP.md) - Models, startup, UI
- [README.md](README.md) - Full documentation
- [QUICK_START.md](QUICK_START.md) - Quick examples

