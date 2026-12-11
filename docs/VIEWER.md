# Launching the Range viewer on another machine

`scripts/launch-viewer.sh` (Linux / macOS) and `scripts/launch-viewer.ps1` (Windows) install what the viewer needs,
build it and serve it on `0.0.0.0:$PORT`. The machine only serves files: the 3D scene is drawn by WebGL in the browser
that opens the page, so the server needs no GPU.

## One line, any machine (clones into `~/range`, checks out `generic-adapters`)

```bash
curl -fsSL https://raw.githubusercontent.com/sudeshgm/range/generic-adapters/scripts/launch-viewer.sh | bash
```

## From a checkout

```bash
git clone -b generic-adapters https://github.com/sudeshgm/range.git && cd range
bash scripts/launch-viewer.sh            # build + serve on port 5173
bash scripts/launch-viewer.sh --update   # pull the latest generic-adapters (fast-forward), rebuild, restart
bash scripts/launch-viewer.sh --stop     # stop the server
```

Windows (PowerShell), from a checkout:

```powershell
git clone -b generic-adapters https://github.com/sudeshgm/range.git; cd range
powershell -ExecutionPolicy Bypass -File scripts\launch-viewer.ps1
```

## Options (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `5173` | port, bound to all interfaces (`0.0.0.0`) |
| `BRANCH` | `generic-adapters` | branch for standalone clones and `--update` |
| `REF` | – | check out a commit or tag instead (detached) |
| `MODE` | `prod` | `prod`: `npm run build`, then `vite preview`; `dev`: the Vite dev server |
| `RANGE_DIR` | `~/range` | where a standalone run clones the repo |
| `GITHUB_TOKEN` | – | only if the repo is private (it is public today); ssh remotes work through `REPO_URL` |
| `FORCE_INSTALL` | – | `1`: run `npm ci` even when `node_modules` is current |
| `NODE_VERSION` | latest v22 LTS | Node to install locally when needed |
| `DETACH` | `1` | `0`: keep the server in the foreground |

Example: `PORT=8080 MODE=dev bash scripts/launch-viewer.sh`.

## What the script does

1. Finds the checkout it lives in, or clones `generic-adapters` into `~/range`.
2. Checks Node: it needs **Node >= 22.12** (TanStack Start's requirement; Vite 8 needs `^20.19 || >=22.12`). If Node is
   missing or older it downloads the official Node 22 LTS into `~/.local/share/range-node` (Windows:
   `%LOCALAPPDATA%\range-node`), without sudo or admin rights. nvm is not required.
3. Runs `npm ci` (from `package-lock.json`) when `node_modules` is missing or the lockfile changed.
4. Builds with `npm run build` (output `.vercel/output`, served by `vite preview`). The build copies all of `public/`
   (including `public/assets/woods`) into the output; the app loads assets from absolute `/assets/...` paths at the root.
5. Stops a server it started earlier, starts the new one in the background (state and logs in `.range-viewer/`,
   git-ignored) and waits until it answers.
6. Prints the local, LAN and public URLs with ready-made links.

Re-running is safe: it reuses the installed dependencies and replaces its own previous server.

## Links

The page opens on Hellas. Click the **Underwood** tab for the woods; the look parameters are read from the URL.

| Look | URL |
|---|---|
| default (Hellas, Mars look `nasa`) | `http://<host>:<port>/` |
| Mars look `classic` | `http://<host>:<port>/?marslook=classic` |
| Mars look `nasa_v2` (patchy NASA ground) | `http://<host>:<port>/?marslook=nasa_v2`; Python: `MARS_LOOK=nasa_v2` |
| woods_v2 (default Underwood car: suv_v4, the GAZ-67 open jeep) | `http://<host>:<port>/?woodslook=woods_v2` (then click Underwood) |
| woods_v2 + the old Kenney truck | `http://<host>:<port>/?woodslook=woods_v2&suvlook=default` (then click Underwood) |
| woods_v2 + suv_v2 | `http://<host>:<port>/?woodslook=woods_v2&suvlook=suv_v2` (then click Underwood) |
| woods_v3 + suv_v3 (CGI-style lighting, shadows on the rover camera, muddy SUV) | `http://<host>:<port>/?woodslook=woods_v3&suvlook=suv_v3` (then click Underwood); Python: `WOODS_LOOK=woods_v3 SUV_LOOK=suv_v3` with `WOODS_RENDERER=three` |

There is no URL parameter for the world; the world is chosen with the Hellas / Underwood / Circuit tabs.

## Reaching the viewer from your computer

- Azure: add an inbound rule for TCP `PORT` in the VM's network security group (portal: VM > Networking > Add inbound
  port rule). On a Windows VM also allow it in Windows Defender Firewall.
- Or an SSH tunnel, with no firewall change: `ssh -L 5173:localhost:5173 <user>@<vm-address>`, then open
  `http://localhost:5173/` on your computer.

The browser needs WebGL 2 with hardware acceleration for smooth woods_v2 rendering; software rendering works but is slow.
