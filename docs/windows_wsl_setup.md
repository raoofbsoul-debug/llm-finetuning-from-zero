# Windows setup: WSL2, Ubuntu, and the course Python environment

**Audience:** Students using Windows 10 or Windows 11 who are new to Linux. Complete this setup **before Lesson 1**. WSL means *Windows Subsystem for Linux*; it allows you to run Ubuntu commands from Windows.

> **Know which terminal you are using.** Commands marked **Windows PowerShell** run in an elevated Windows PowerShell window. Commands marked **Ubuntu** run inside the Ubuntu terminal. Do not copy a Linux command into PowerShell (or vice versa).

## Part A — Install Ubuntu with WSL2 (Windows PowerShell)

### A1. Check prerequisites

- A supported, up-to-date Windows 11 or Windows 10 installation (Windows 10 version 2004/build 19041 or later is required for the standard WSL installation command).
- Administrator permission to install Windows features.
- An internet connection and sufficient disk space to download Ubuntu and Python packages.
- Hardware virtualization enabled. If WSL reports a virtualization error, check **Task Manager → Performance → CPU → Virtualization**; ask an instructor or IT administrator about enabling virtualization in UEFI/BIOS.
- An NVIDIA GPU is **optional for Lesson 1**. CPU inference is slower, but it works.

### A2. Install WSL and Ubuntu

1. Open the Windows Start menu, search for **PowerShell**, and select **Run as administrator**.
2. Run:

```powershell
wsl --install -d Ubuntu
```

3. Restart Windows **if prompted**. Launch **Ubuntu** from the Start menu (or run `wsl -d Ubuntu`).
4. On the first Ubuntu launch, choose a new **Linux username** and **password**. The password does not appear while you type it; this is normal. This account is separate from your Windows login.

If the installation says WSL is already installed, use `wsl --list --verbose` to inspect existing distributions; do **not** delete them. If `wsl --install` stalls during downloading, see Microsoft's installation documentation for the `--web-download` option.

### A3. Confirm WSL2 (Windows PowerShell)

Open a new Windows PowerShell window:

```powershell
wsl --list --verbose
wsl --status
```

The installed Ubuntu distribution should show **VERSION 2**. If it shows **1**, use its **exact displayed distribution name**:

```powershell
wsl --set-version Ubuntu 2
```

If your distribution is named something else (for example `Ubuntu-24.04`), replace `Ubuntu` with that name. Conversion can take time. Avoid resetting, unregistering, or deleting a distribution to troubleshoot it: that can erase Linux files.

## Part B — Prepare Ubuntu (Ubuntu terminal)

Open **Ubuntu**, not PowerShell, and run:

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y python3 python3-venv python3-pip git ca-certificates
python3 --version
git --version
```

`sudo` asks for the Linux password selected during Ubuntu setup. If `python3 -m venv` fails due to a missing package, run `sudo apt install -y python3-venv` again.

### B1. Create the workspace in the Linux filesystem

Use a folder under `~/`, rather than `/mnt/c/...`, for better Linux development workflows:

```bash
mkdir -p ~/AI-Engineering-Portfolio
cd ~/AI-Engineering-Portfolio
```

## Part C — Obtain the teaching repository (Ubuntu terminal)

When the GitHub repository has been published:

```bash
git clone https://github.com/raoofbsoul-debug/llm-finetuning-from-zero.git
cd llm-finetuning-from-zero
```

Alternatively, download the repository ZIP from GitHub, unzip it under `~/AI-Engineering-Portfolio`, and `cd` into the extracted repository folder. The repository must contain `requirements.txt`, `setup/check_environment.py`, and `lessons/lesson_01/`.

## Part D — Set up the isolated course environment (Ubuntu terminal)

Run these commands **from the repository root**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Your prompt should now start with `(.venv)`. Verify it:

```bash
which python
python --version
```

The `which python` path should point into `llm-finetuning-from-zero/.venv/bin/python`.

### D1. Install PyTorch and the course dependencies

**CPU-only pathway (no NVIDIA GPU):**

```bash
python -m pip install -r requirements.txt
```

**NVIDIA GPU pathway:** In the **Ubuntu** environment, open the [official PyTorch install selector](https://pytorch.org/get-started/locally/), select **Linux → Pip → Python → a supported CUDA build**, and run the command it provides **inside the activated `.venv`**, followed by:

```bash
python -m pip install -r requirements.txt
```

Do not copy a guessed CUDA wheel URL from a different machine. The appropriate PyTorch build depends on driver support, Python version, and platform. The starter `requirements.txt` includes PyTorch as well as Transformers, and an already compatible PyTorch build normally satisfies that requirement.

### D2. Optional NVIDIA verification (Windows + Ubuntu)

If you have a supported NVIDIA GPU, install or update the **Windows NVIDIA driver** using NVIDIA's official driver tools; restart if required. **Do not install an NVIDIA Linux display driver inside WSL**. CUDA-capable PyTorch wheels normally provide their user-space runtime dependencies; the full CUDA toolkit is not needed merely to run Lesson 1 inference.

In **Ubuntu**, run:

```bash
nvidia-smi
```

If `nvidia-smi` is not found, try `/usr/lib/wsl/lib/nvidia-smi` and consult the NVIDIA CUDA-on-WSL guide. Then verify using Python:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

`CUDA: False` does not stop Lesson 1. Students can run CPU inference; later training lessons will require appropriately sized hardware or a cloud GPU.

## Part E — Verify the installation and complete Lesson 1 (Ubuntu terminal)

Ensure `(.venv)` appears in your terminal, then run from the repository root:

```bash
python setup/check_environment.py
python -m unittest discover -s tests -v
python lessons/lesson_01/run_baseline.py --limit 3
```

For a guaranteed CPU pathway:

```bash
python lessons/lesson_01/run_baseline.py --device cpu --limit 1
```

The first model execution downloads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face. An internet connection is needed, and CPU generation can be slow. The resulting file is `outputs/lesson_01/baseline_predictions.jsonl`.

### E1. Returning for Lessons 2–10

Each time you reopen **Ubuntu**:

```bash
cd ~/AI-Engineering-Portfolio/llm-finetuning-from-zero
source .venv/bin/activate
```

Run the lesson's Python command from the repository root. When finished, `deactivate` exits the virtual environment. **Do not recreate the environment each day.** Install any newly introduced requirements inside this same environment (or make a new environment if a later lesson requests one).

## Troubleshooting

| Symptom | First check / action |
|---|---|
| `wsl` command not recognized | Update Windows; check Microsoft WSL installation requirements; use an elevated PowerShell window |
| WSL error about virtualization | Confirm virtualization is enabled in Task Manager; ask your administrator to enable required Windows features/UEFI virtualization |
| Installation completed but Ubuntu does not open | Restart Windows if prompted; run `wsl --list --verbose` and use the exact distribution name |
| Linux password not visible | Normal; type the password and press Enter |
| `python3 -m venv` fails | In Ubuntu: `sudo apt install -y python3-venv` |
| `pip` says externally managed environment | Activate `.venv`; run `python -m pip ...`, not system `pip` |
| `torch.cuda.is_available()` is false | Check GPU exists, Windows NVIDIA driver is compatible, WSL2 is active, and PyTorch is CUDA-enabled; CPU is fine for Lesson 1 |
| Out-of-memory during model loading | Use `--device cpu --limit 1`; close other memory-intensive applications |
| `ModuleNotFoundError` | Confirm `source .venv/bin/activate` and rerun `python -m pip install -r requirements.txt` |
| File not found | Make sure you are at the repository root using `pwd` and `ls` |
| GitHub clone authentication problem | Public repository cloning should not require login; verify repository URL and that the repository is published |

## Student setup checklist

- [ ] WSL2 is installed and Ubuntu launches
- [ ] Ubuntu appears as VERSION 2 in `wsl --list --verbose`
- [ ] Python and Git work inside Ubuntu
- [ ] Repository is cloned under the Linux home directory
- [ ] The `.venv` environment activates
- [ ] Dependencies install successfully
- [ ] `setup/check_environment.py` runs
- [ ] Offline tests pass
- [ ] Lesson 1 writes `baseline_predictions.jsonl`
- [ ] Student can explain the difference between **Windows PowerShell**, **Ubuntu**, and a **Python virtual environment**

## Official references

- Microsoft. *Install WSL*. https://learn.microsoft.com/en-us/windows/wsl/install
- Microsoft. *Set up a WSL development environment*. https://learn.microsoft.com/en-us/windows/wsl/setup/environment
- Ubuntu. *Install Ubuntu on WSL 2*. https://ubuntu.com/wsl/docs/stable/howto/install-ubuntu-wsl2/
- NVIDIA. *CUDA on WSL User Guide*. https://docs.nvidia.com/cuda/wsl-user-guide/
- PyTorch. *Get Started Locally*. https://pytorch.org/get-started/locally/
