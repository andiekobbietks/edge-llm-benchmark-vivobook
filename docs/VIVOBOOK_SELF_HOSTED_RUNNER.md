# VivoBook Windows self-hosted runner setup

This guide registers the ASUS VivoBook as a repository-scoped GitHub Actions runner for the optional OpenVINO benchmark job.

> **Security warning:** a self-hosted runner executes workflow code on your actual laptop. GitHub advises against using self-hosted runners for public repositories in most cases because untrusted workflow code can compromise the machine. This workflow is manual-only and the VivoBook job is gated to the repository's default branch, but that does not make an exposed public-repository runner risk-free. The safest arrangement is to use a private repository/mirror for the runner, or keep the runner offline and register it only for a controlled benchmark session. Never run untrusted pull-request code on it. Do not store personal files, SSH keys, cloud credentials or production secrets in the runner account.

## 1. Prepare the laptop

1. Use the ASUS VivoBook with Intel Core i5-1135G7 and Windows x64.
2. Connect the laptop to mains power. Set Windows sleep to **Never while plugged in** for the duration of the benchmark.
3. Close applications that would compete for CPU or memory. Keep the power mode consistent between runs and record it.
4. Ensure several GB of free disk space for the runner, Python packages and model download. The model is downloaded by the workflow on each fresh runner workspace unless Hugging Face caching is available.
5. Install Python 3.11 x64. During installation, enable the Python launcher and ensure Python is available in PATH. Confirm in PowerShell:

   ```powershell
   py -3.11 --version
   python --version
   ```

6. For CPU benchmarking, the OpenVINO CPU plugin is installed with the Python package. For Iris Xe GPU benchmarking, install a current compatible Intel graphics driver and verify OpenVINO can discover the GPU. The GPU job may fail if the driver/device plugin is unavailable; do not treat that as a performance result.

## 2. Create the runner in GitHub

1. Open the repository: https://github.com/andiekobbietks/edge-llm-benchmark-vivobook
2. Select **Settings → Actions → Runners**.
3. Choose **New self-hosted runner → Windows → x64**.
4. GitHub displays a download command and a time-limited registration token. Use the commands shown on that page for the current runner release. The registration token expires after one hour.
5. Keep the token private. Do not paste it into a chat, commit it to the repository, save it in a script or add it as a GitHub Actions secret.

GitHub's official instructions: https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners

## 3. Download and configure it on Windows

Open **PowerShell as Administrator**. Create the recommended runner directory:

```powershell
New-Item -ItemType Directory -Force C:\actions-runner
Set-Location C:\actions-runner
```

Now copy and run the exact download and extraction commands shown in GitHub's **New self-hosted runner** page. GitHub rotates runner versions, so do not use an old hard-coded download URL from this document.

When the archive is extracted, configure the runner. Replace the placeholder with the one-time token currently displayed by GitHub:

```powershell
.\config.cmd --url https://github.com/andiekobbietks/edge-llm-benchmark-vivobook --token YOUR_ONE_TIME_REGISTRATION_TOKEN --name vivobook-i5-1135g7 --labels vivobook-i5-1135g7
```

The standard `self-hosted`, `Windows` and `X64` labels are assigned automatically unless you explicitly disable default labels. The command adds the custom `vivobook-i5-1135g7` label required by this repository's workflow.

During configuration:
- Accept the repository URL shown above.
- Use the runner name `vivobook-i5-1135g7`.
- Add the custom label exactly as shown.
- Use the default work folder unless you have a reason to change it.
- If prompted to install as a Windows service, choose based on your intended use. For a first test, running interactively is simpler.

If you configure it as a service, use the runner's documented service installation prompt and start the service from an elevated PowerShell window. Do not run the runner service under an account that has access to personal or production credentials.

## 4. Start the runner and confirm it is online

For an interactive first test:

```powershell
Set-Location C:\actions-runner
.\run.cmd
```

Leave that PowerShell window open. A connected runner should report **Listening for Jobs**.

In GitHub, return to **Settings → Actions → Runners**. Confirm the runner appears as **Idle** and has all four labels:

- `self-hosted`
- `Windows`
- `X64`
- `vivobook-i5-1135g7`

If it shows Offline, confirm `run.cmd` is still running and that the laptop can reach GitHub over HTTPS. GitHub's troubleshooting guide: https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/monitor-and-troubleshoot

## 5. Run the benchmark safely

The benchmark workflow is manual-only. It does not schedule the VivoBook job for ordinary pushes or pull requests.

1. Ensure the runner is online and idle.
2. Open **Actions → OpenVINO cross-hardware benchmark**.
3. Select **Run workflow** and use the repository's default branch.
4. Start with `vivobook_device = CPU`, `generated_tokens = 256`, and `repeats = 5`.
5. Set `run_vivobook = true` only when you intend to use the laptop.
6. Keep the GitHub-hosted CPU job as the separate reference. It is not a fixed processor model, so inspect the recorded host metadata.
7. Wait for the VivoBook job to finish and download its artifact.

The artifact should include:
- `benchmark.json`: machine-readable run metadata and individual measurements.
- `runs.csv`: one row per measured repetition.
- `pip-freeze.txt`: installed Python dependency versions.
- `host-runtime.txt`: Windows host information.

Do not compare the Iris Xe result with CPU results until the device is actually detected and the job reports success. GPU failure is a compatibility result, not a zero-throughput observation.

## 6. Re-run and remove the runner

- Keep the laptop plugged in and use the same Windows power mode for comparable experiments.
- Run at least five repetitions for exploratory work; use ten or more and repeat on another day before making a provider-selection claim.
- Download and archive important workflow artifacts before their configured retention period expires.
- When finished, stop the interactive runner with Ctrl+C.
- To remove the registration, use **Settings → Actions → Runners**, select the runner and remove it, then follow GitHub's local removal instructions. Do not leave an unused runner registered and unattended.

## Troubleshooting checklist

| Symptom | Check |
|---|---|
| Runner never appears | Token expiry, repository URL, outbound HTTPS and configuration output |
| Runner is Offline | `run.cmd` / service state, Windows sleep and network connectivity |
| Job remains queued | All four labels match exactly and runner is Idle |
| Python not found | Python 3.11 x64 installation and PATH; verify `py -3.11 --version` |
| Model download fails | Network access, Hugging Face repository/revision, available disk and optional HF_TOKEN for gated models |
| OpenVINO CPU fails | Python architecture/version, package installation and runner logs |
| OpenVINO GPU fails | Intel driver, Iris Xe availability and OpenVINO GPU plugin/device discovery |
| Laptop becomes unstable | Stop the run, check memory pressure and thermal/power conditions; do not discard the failure record |

## Security and runner references

- Add a runner: https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners
- Runner labels: https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/apply-labels
- Use labels in workflows: https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/use-in-a-workflow
- Secure use of GitHub Actions: https://docs.github.com/en/actions/reference/security/secure-use
