# ugv_pipeline_gui.py
"""
UGV One-Click GUI: Pi (container) -> Windows -> Preprocess -> WSL Docker ORB-SLAM2 -> Exportar PLY

Flujo:
1) SSH a Raspberry Pi (usuario/clave o clave SSH)
2) docker cp desde contenedor (en la Pi) a /home/<usuario>/export/<pull_id>
3) SFTP descarga a C:\datasets_mina\pull_<pull_id>
4) Preprocesa (parchea carpeta_rgb, carpeta_depth, salida_base) -> genera dataset (p.ej. 'exploracion_0')
5) Copia a WSL como nombre único: exploracion_0__pull_<pull_id>
6) Ejecuta ORB-SLAM2 en contenedor WSL ya corriendo (orbslam2_Map)
7) Ejecuta expv5.py para crear PLY y lo copia a C:\datasets_mina\pull_<pull_id>\mapas

Requisitos en Windows:
  pip install PySimpleGUI paramiko scp
"""

import os
import re
import sys
import stat
import time
import shutil
import shlex
import tempfile
import subprocess
from pathlib import Path

import FreeSimpleGUI as sg
import paramiko
from scp import SCPClient  # no se usa directamente

# ==== CONFIG EDITABLE (si cambia tu usuario WSL) ====
WSL_USER_HOME = "/home/yeseniacz"  # cambia si tu usuario WSL es otro
WSL_PLY_STAGE = f"{WSL_USER_HOME}/ply_exports"

# ------------------------- Helpers -------------------------

def log(window, msg: str):
    window['-LOG-'].print(msg)
    window.refresh()

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p

def rmtree_if_exists(p: Path):
    try:
        if p.exists():
            shutil.rmtree(p)
    except Exception:
        pass

def win_to_mnt(win_path: Path) -> str:
    """C:\foo\bar -> /mnt/c/foo/bar (para usar dentro de WSL)."""
    p = str(win_path).replace("\\", "/")
    drive = p[0].lower()
    rest = p[2:] if p[1:3] == ":/" else p
    return f"/mnt/{drive}/{rest}"

# --------------------- SSH / SFTP helpers ---------------------

def _create_ssh_client(host, user, password=None, key_path=None, port=22, timeout=20):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    if key_path:
        pkey = paramiko.RSAKey.from_private_key_file(key_path)
        client.connect(hostname=host, port=port, username=user, pkey=pkey, timeout=timeout)
    else:
        client.connect(hostname=host, port=port, username=user, password=password, timeout=timeout)
    return client

def _run_ssh(cmd, ssh: paramiko.SSHClient):
    stdin, stdout, stderr = ssh.exec_command(cmd)
    rc = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8', errors='ignore')
    err = stderr.read().decode('utf-8', errors='ignore')
    return rc, out, err

def sftp_download_tree(ssh: paramiko.SSHClient, remote_dir: str, local_dir: Path, window=None):
    sftp = ssh.open_sftp()
    remote_dir = remote_dir.rstrip('/')
    ensure_dir(local_dir)

    def _walk(rdir, ldir):
        ensure_dir(ldir)
        for item in sftp.listdir_attr(rdir):
            rpath = f"{rdir}/{item.filename}"
            lpath = ldir / item.filename
            if stat.S_ISDIR(item.st_mode):
                _walk(rpath, lpath)
            else:
                if window:
                    log(window, f"Descargando {rpath} -> {lpath}")
                sftp.get(rpath, str(lpath))

    _walk(remote_dir, local_dir)
    sftp.close()

# ------------------- Pi container: listar sesiones (opcional) -------------------

def _list_sessions_in_container(ssh: paramiko.SSHClient, ctr_name: str, base_dir: str):
    cmd = (
        "docker exec " + shlex.quote(ctr_name) + " bash -lc " +
        repr("ls -1d " + base_dir.rstrip('/') + "/exploracion_* 2>/dev/null | xargs -n1 basename")
    )
    rc, out, _ = _run_ssh(cmd, ssh)
    if rc != 0:
        return []
    names = [ln.strip() for ln in out.splitlines() if ln.strip()]
    import re as _re
    def _key(s):
        m = _re.search(r'(\d+)$', s)
        return int(m.group(1)) if m else -1
    names.sort(key=_key)
    return names

# ------------------- Preprocess patcher -------------------
PATCH_RGB_RE   = re.compile(r"^(\s*carpeta_rgb\s*=\s*Path\().*$", re.MULTILINE)
PATCH_DEPTH_RE = re.compile(r"^(\s*carpeta_depth\s*=\s*Path\().*$", re.MULTILINE)
PATCH_OUT_RE   = re.compile(r"^(\s*salida_base\s*=\s*).*$", re.MULTILINE)

def patch_and_run_preprocess(orig_script: Path, in_rgb: Path, in_depth: Path,
                             salida_base: str, py_exe=sys.executable, cwd=None, window=None):
    temp_dir = Path(tempfile.mkdtemp(prefix='preproc_gui_'))
    patched = temp_dir / (orig_script.stem + "_patched.py")
    src = orig_script.read_text(encoding='utf-8')

    def _repl_rgb(m):   return f"carpeta_rgb   = Path(r'{in_rgb.as_posix()}')    # patched by GUI"
    def _repl_depth(m): return f"carpeta_depth = Path(r'{in_depth.as_posix()}')  # patched by GUI"
    def _repl_out(m):   return f"salida_base   = '{salida_base}'  # patched by GUI"
    src = PATCH_RGB_RE.sub(_repl_rgb, src)
    src = PATCH_DEPTH_RE.sub(_repl_depth, src)
    src = PATCH_OUT_RE.sub(_repl_out, src)

    # Permite imports de helpers junto al main.py
    src = "import sys\n" + f"sys.path.insert(0, r'{orig_script.parent.as_posix()}')\n" + src

    # Copiar helpers retinex*.py si existieran
    for helper in orig_script.parent.glob('retinex*.py'):
        shutil.copy2(helper, temp_dir / helper.name)

    patched.write_text(src, encoding='utf-8')

    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    cmd = [py_exe, str(patched)]
    if window:
        window['-LOG-'].print(f"Ejecutando preproceso: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=(cwd or temp_dir),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=env, encoding='utf-8', errors='replace')
    out = proc.stdout.replace('✓', 'OK')
    if window:
        window['-LOG-'].print(out)
    if proc.returncode != 0:
        raise RuntimeError("Preprocesamiento falló (ver log arriba)")

    # Buscar carpeta <salida_base>_*
    out_root = None
    for d in sorted((cwd and Path(cwd) or temp_dir).glob(f"{salida_base}_*"),
                    key=lambda p: p.stat().st_mtime, reverse=True):
        out_root = d; break
    if not out_root:
        raise FileNotFoundError("No se encontró carpeta de salida tras preprocesar")

    return out_root

# ----------------------- WSL helpers / ORB-SLAM2 -----------------------

def _wsl(window, distro, *args):
    """Ejecuta un comando dentro de WSL y muestra el log."""
    proc = subprocess.run(['wsl','-d',distro,'--'] + list(args),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if window:
        window['-LOG-'].print(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError("Comando WSL falló")
    return proc

def wait_for_wsl_file(window, distro, path, tries=10, delay=0.6):
    """Espera a que aparezca un archivo en WSL (útil tras copiar desde /mnt/c)."""
    q = shlex.quote(path)
    for _ in range(tries):
        p = subprocess.run(['wsl','-d',distro,'--','bash','-lc', f'test -f {q} && echo OK || echo NO'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if 'OK' in p.stdout:
            return True
        time.sleep(delay)
    log(window, f"[timeout] No apareció {path} tras copiar.")
    return False

def run_orbslam2_wsl_exec_existing(dataset_wsl_path: str, distro: str, ctr: str, window=None):
    """Copia el dataset al contenedor en ejecución y lanza ORB-SLAM2 (borra destino previo)."""
    from pathlib import Path as _P
    job = _P(dataset_wsl_path).name
    dst = f"/home/ORB_SLAM2/datasetsPruebas/{job}"

    log(window, f"ORB-SLAM2 (WSL · docker exec) — job={job}")
    _wsl(window, distro, 'docker','exec',ctr,'mkdir','-p','/home/ORB_SLAM2/datasetsPruebas')
    _wsl(window, distro, 'docker','exec',ctr,'bash','-lc', f'rm -rf {shlex.quote(dst)}')
    _wsl(window, distro, 'docker','cp', dataset_wsl_path, f'{ctr}:{dst}')
    _wsl(window, distro, 'docker','exec','-e','DISPLAY=${DISPLAY:-}', ctr, 'bash','-lc',
         f"cd /home/ORB_SLAM2 && ./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt "
         f"{dst}/virtual.yaml {dst} {dst}/associations.txt")

def generate_map_in_container(distro: str, ctr: str, dataset_wsl_path: str, ply_name: str, window=None):
    """Ejecuta expv5.py dentro del contenedor; guarda /home/ORB_SLAM2/<ply_name>."""
    from pathlib import Path as _P
    job = _P(dataset_wsl_path).name
    dst = f"/home/ORB_SLAM2/datasetsPruebas/{job}"
    log(window, f"Generando PLY en contenedor: {ply_name}")
    _wsl(window, distro, 'docker','exec', ctr, 'bash','-lc',
         f"cd /home/ORB_SLAM2 && "
         f"python3 expv5.py --yaml {shlex.quote(dst + '/virtual.yaml')} --save {shlex.quote(ply_name)} && "
         f"echo '[OK] Mapa generado: /home/ORB_SLAM2/{ply_name}'")

# -------------- Copia de PLY: contenedor → WSL → Windows (/mnt/c) --------------

def _win_path_to_mntc(win_path: Path) -> str:
    p = str(win_path).replace('\\', '/')
    drive = p[0].lower()
    rest = p[2:] if p[1:3] == ':/' else p
    return f"/mnt/{drive}/{rest}"

def copy_ply_to_windows_via_mntc(distro: str, ctr: str, ply_name: str,
                                 dest_windows_pull_dir: Path, window=None) -> Path:
    """Copia el PLY del contenedor a WSL y de ahí a Windows\<pull>\mapas."""
    ply_in_ctr = f"/home/ORB_SLAM2/{ply_name}"
    win_maps_dir = dest_windows_pull_dir / "mapas"
    ensure_dir(win_maps_dir)

    # 1) stage en WSL
    _wsl(window, distro, 'bash','-lc', f'mkdir -p {shlex.quote(WSL_PLY_STAGE)}')
    _wsl(window, distro, 'bash','-lc', f'rm -f {shlex.quote(WSL_PLY_STAGE + "/" + ply_name)} || true')
    # 2) contenedor -> WSL
    _wsl(window, distro, 'docker','cp', f'{ctr}:{ply_in_ctr}', f'{WSL_PLY_STAGE}/')
    # 3) WSL -> Windows
    maps_mnt = _win_path_to_mntc(win_maps_dir)
    _wsl(window, distro, 'bash','-lc',
         f'mkdir -p {shlex.quote(maps_mnt)} && '
         f'cp -f {shlex.quote(WSL_PLY_STAGE + "/" + ply_name)} {shlex.quote(maps_mnt + "/")} && '
         f'ls -l {shlex.quote(maps_mnt + "/" + ply_name)}')

    final_path = win_maps_dir / ply_name
    log(window, f"[OK] PLY copiado a Windows: {final_path}")
    return final_path

# ------------------------- GUI -------------------------

def make_window():
    try:
        sg.theme('SystemDefault')
    except Exception:
        pass

    inner = [
        # Pi SSH
        [sg.Text('Pi 5 conexión SSH')],
        [sg.Text('IP'), sg.Input('192.168.100.211', key='-PI_IP-', size=(16,1)),
         sg.Text('Usuario'), sg.Input('lesly', key='-PI_USER-', size=(12,1)),
         sg.Text('Puerto'), sg.Input('22', key='-PI_PORT-', size=(6,1))],
        [sg.Checkbox('Usar clave', key='-USE_KEY-'),
         sg.Input(key='-KEY_PATH-', size=(40,1), disabled=True),
         sg.FileBrowse('Buscar clave', target='-KEY_PATH-', disabled=True)],
        [sg.Text('o Contraseña'), sg.Input('230819', password_char='*', key='-PI_PASS-', size=(20,1))],
        [sg.HorizontalSeparator()],

        # Origen en Pi (contenedor)
        [sg.Text('Origen en la Pi (dentro del CONTENEDOR Docker)')],
        [sg.Text('Nombre contenedor'), sg.Input('ugv_gui', key='-CTR-')],
        [sg.Text('Base sesiones en contenedor'),
         sg.Input('/root/Desktop/D435_sessions', key='-CTR_BASE-', size=(42,1)),
         sg.Button('Detectar sesiones', key='-SCAN_SESS-')],
        [sg.Text('Exploración'),
         sg.Combo(values=[], key='-SESSION-', size=(28,1)),
         sg.Button('Usar última', key='-USE_LAST-')],
        [sg.Text('Ruta efectiva'),
         sg.Input(key='-CTR_PATH-', size=(52,1), disabled=True)],
        [sg.Text('Exportar en Pi a'),
         sg.Input('/home/lesly/export', key='-PI_EXPORT-', size=(40,1))],
        [sg.HorizontalSeparator()],

        # Destino Windows
        [sg.Text('Destino local (Windows)')],
        [sg.Text('Workspace'),
         sg.Input('C:\\datasets_mina', key='-WS-', size=(50,1)), sg.FolderBrowse('Elegir…')],
        [sg.HorizontalSeparator()],

        # Preprocesamiento
        [sg.Text('Preprocesamiento')],
        [sg.Text('Script (*.py)'),
         sg.Input('C:\\Users\\yesen\\OneDrive\\Escritorio\\MSR\\main.py', key='-PREP_SCRIPT-', size=(50,1)),
         sg.FileBrowse('Elegir…')],
        [sg.Text('Subcarpeta RGB'), sg.Input('rgb', key='-SUB_RGB-', size=(15,1)),
         sg.Text('Subcarpeta DEPTH'), sg.Input('depth', key='-SUB_D-', size=(15,1))],
        [sg.Text('Salida base'), sg.Input('exploracion', key='-SALIDA-', size=(20,1))],
        [sg.HorizontalSeparator()],

        # WSL / Docker
        [sg.Text('WSL + Docker ORB-SLAM2 (contenedor existente)')],
        [sg.Text('WSL distro'), sg.Input('Ubuntu-20.04', key='-WSL_DISTRO-', size=(18,1)),
         sg.Text('Ruta datasets en WSL'),
         sg.Input(f'{WSL_USER_HOME}/datasets', key='-WSL_DATA-', size=(38,1))],
        [sg.Text('Contenedor en ejecución'), sg.Input('orbslam2_Map', key='-WSL_CTR-', size=(22,1))],
        [sg.Text('Mostrar visor (requiere X11)'), sg.Checkbox('Sí', key='-SHOW-')],
        [sg.HorizontalSeparator()],

        [sg.Button('Start', key='-GO-', size=(12,1)), sg.Button('Salir')],
        [sg.Multiline(size=(110,22), key='-LOG-', autoscroll=True, write_only=True)],
    ]

    layout = [[sg.Column(inner, scrollable=True, vertical_scroll_only=True, size=(980, 620), key='-SCROLL-')]]
    w = sg.Window('UGV One-Click: Pi → Preprocess → ORB-SLAM2 → PLY', layout,
                  resizable=True, finalize=True, size=(1000, 720), location=(80, 60))
    w['-SCROLL-'].expand(expand_x=True, expand_y=True)
    return w

# ------------------------- MAIN -------------------------

def main():
    window = make_window()

    while True:
        ev, vals = window.read()
        if ev in (sg.WIN_CLOSED, 'Salir'):
            break

        if ev == '-USE_KEY-':
            use = vals['-USE_KEY-']
            window['-KEY_PATH-'].update(disabled=not use)

        if ev == '-SCAN_SESS-':
            try:
                pi_ip     = vals['-PI_IP-'].strip()
                pi_user   = vals['-PI_USER-'].strip()
                pi_port   = int(vals['-PI_PORT-'])
                pi_pass   = vals['-PI_PASS-'] if not vals['-USE_KEY-'] else None
                key_path  = vals['-KEY_PATH-'] if vals['-USE_KEY-'] else None
                ctr_name  = vals['-CTR-'].strip()
                base_dir  = vals['-CTR_BASE-'].strip()
                if not pi_ip or not ctr_name or not base_dir:
                    sg.popup_error('Completa IP/credenciales, contenedor y base de sesiones')
                    continue
                log(window, f"Conectando a {pi_user}@{pi_ip} para listar sesiones...")
                ssh = _create_ssh_client(pi_ip, pi_user, password=pi_pass, key_path=key_path, port=pi_port)
                sessions = _list_sessions_in_container(ssh, ctr_name, base_dir)
                ssh.close()
                if not sessions:
                    sg.popup('No se encontraron carpetas exploracion_* en ' + base_dir)
                window['-SESSION-'].update(values=sessions)
                if sessions:
                    window['-SESSION-'].update(value=sessions[-1])
                    sel = sessions[-1]
                    window['-CTR_PATH-'].update(base_dir.rstrip('/') + '/' + sel)
            except Exception as e:
                sg.popup_error(f'Error al detectar sesiones: {e}')
            continue

        if ev == '-USE_LAST-':
            base_dir = vals['-CTR_BASE-'].strip()
            sel = vals['-SESSION-']
            if not sel:
                sg.popup('Primero presiona "Detectar sesiones"')
            else:
                window['-CTR_PATH-'].update(base_dir.rstrip('/') + '/' + sel)
            continue

        if ev == '-GO-':
            ssh = None
            try:
                # Entradas
                pi_ip     = vals['-PI_IP-'].strip()
                pi_user   = vals['-PI_USER-'].strip()
                pi_port   = int(vals['-PI_PORT-'])
                pi_pass   = vals['-PI_PASS-'] if not vals['-USE_KEY-'] else None
                key_path  = vals['-KEY_PATH-'] if vals['-USE_KEY-'] else None

                ctr_name  = vals['-CTR-'].strip()
                ctr_base  = vals['-CTR_BASE-'].strip()
                sel       = vals['-SESSION-']
                ctr_path  = vals['-CTR_PATH-'].strip()
                if not ctr_path:
                    if not (ctr_base and sel):
                        raise RuntimeError('Selecciona una exploración o define ruta efectiva')
                    ctr_path = (ctr_base.rstrip('/') + '/' + sel)
                ctr_path  = ctr_path.rstrip('/')

                pi_export = vals['-PI_EXPORT-'].strip().rstrip('/')

                ws        = Path(vals['-WS-']).expanduser().resolve()
                prep_py   = Path(vals['-PREP_SCRIPT-']).expanduser().resolve()
                sub_rgb   = vals['-SUB_RGB-'].strip()
                sub_d     = vals['-SUB_D-'].strip()
                salida    = vals['-SALIDA-'].strip()

                distro       = vals['-WSL_DISTRO-'].strip() or 'Ubuntu-20.04'
                base_wsl     = vals['-WSL_DATA-'].strip() or f'{WSL_USER_HOME}/datasets'
                ctr_running  = vals['-WSL_CTR-'].strip() or 'orbslam2_Map'

                if not pi_ip or not ws or not prep_py.exists():
                    sg.popup_error('Faltan datos: IP/Workspace/Script. Revisa.')
                    continue

                # pull folder único en Windows
                pull_id = time.strftime('%Y%m%d_%H%M%S')
                remote_job_dir = f"{pi_export}/{pull_id}"
                local_pull_dir = ensure_dir(ws / f"pull_{pull_id}")

                # 1) SSH
                log(window, f"Conectando a {pi_user}@{pi_ip}:{pi_port} ...")
                ssh = _create_ssh_client(pi_ip, pi_user, password=pi_pass, key_path=key_path, port=pi_port)
                log(window, "SSH OK")

                # 2) docker cp en la Pi: contenedor -> export/<pull_id>/from_container
                rc, _, err = _run_ssh(f"mkdir -p {shlex.quote(remote_job_dir)}", ssh)
                if rc != 0:
                    raise RuntimeError(f"No se pudo crear {remote_job_dir}: {err}")

                log(window, f"Extrayendo desde contenedor '{ctr_name}': {ctr_path} -> {remote_job_dir}")
                docker_cp_cmd = (
                    f"docker cp {shlex.quote(ctr_name)}:{shlex.quote(ctr_path)} "
                    f"{shlex.quote(remote_job_dir)}/from_container"
                )
                rc, out, err = _run_ssh(docker_cp_cmd, ssh)
                if rc != 0:
                    raise RuntimeError(f"docker cp falló: {err}\n{out}")
                log(window, "docker cp OK")

                # 3) SFTP -> Windows
                log(window, f"Descargando a {local_pull_dir} ...")
                sftp_download_tree(ssh, f"{remote_job_dir}/from_container", local_pull_dir, window)
                log(window, "Descarga completa")

                # 4) Preprocesamiento (parcheo al vuelo)
                in_rgb   = local_pull_dir / sub_rgb
                in_depth = local_pull_dir / sub_d
                if not in_rgb.exists() or not in_depth.exists():
                    raise FileNotFoundError(f"No se hallaron subcarpetas {sub_rgb} y {sub_d} dentro del pull")

                log(window, f"Preprocesando (RGB={in_rgb}, DEPTH={in_depth})")
                dataset_dir = patch_and_run_preprocess(prep_py, in_rgb, in_depth, salida,
                                                       py_exe=sys.executable, cwd=local_pull_dir, window=window)
                log(window, f"Dataset listo en: {dataset_dir}")

                # --- Nombre único para WSL/Contenedor ---
                src_name   = Path(dataset_dir).name            # normalmente 'exploracion_0'
                job_unique = f"{src_name}__pull_{pull_id}"     # ej: exploracion_0__pull_20250923_001942
                log(window, f"[ID único] {job_unique}")

                # 5) Copiar dataset a WSL (haciendo el cp *dentro de WSL* y con comillas seguras)
                src_mnt    = win_to_mnt(Path(dataset_dir))  # /mnt/c/...
                dst_dir    = f"{base_wsl.rstrip('/')}/{job_unique}"
                dst_parent = os.path.dirname(dst_dir)

                q_src    = shlex.quote(src_mnt)
                q_dst    = shlex.quote(dst_dir)
                q_parent = shlex.quote(dst_parent)

                log(window, f"Copiando dataset a WSL (cp -a): {src_mnt} -> {dst_dir}")
                _wsl(window, distro, 'bash','-lc',
                     f'rm -rf {q_dst} && mkdir -p {q_parent} && cp -a {q_src} {q_dst} && ls -l {q_dst}')

                # Verificación de archivos clave con reintentos
                if not wait_for_wsl_file(window, distro, f'{dst_dir}/virtual.yaml'):
                    raise RuntimeError("virtual.yaml no apareció en WSL tras copiar")
                if not wait_for_wsl_file(window, distro, f'{dst_dir}/associations.txt'):
                    raise RuntimeError("associations.txt no apareció en WSL tras copiar")

                dataset_wsl_path = dst_dir
                log(window, f"WSL dataset path = {dataset_wsl_path}")

                if vals['-SHOW-']:
                    log(window, "Para visor en WSL asegúrate de DISPLAY=:0 dentro de la distro.")

                # 6) Ejecutar ORB-SLAM2
                run_orbslam2_wsl_exec_existing(dataset_wsl_path, distro, ctr=ctr_running, window=window)

                # 7) Generar mapa PLY dentro del contenedor
                ply_name = f"mapa_{job_unique}.ply"
                generate_map_in_container(distro, ctr_running, dataset_wsl_path, ply_name, window=window)

                # 8) Copiar PLY de contenedor -> WSL -> Windows\mapas del pull actual
                ply_on_windows = copy_ply_to_windows_via_mntc(
                    distro=distro,
                    ctr=ctr_running,
                    ply_name=ply_name,
                    dest_windows_pull_dir=Path(local_pull_dir),
                    window=window
                )

                log(window, f"Pipeline COMPLETO. Mapa: {ply_on_windows}")

            except Exception as e:
                sg.popup_error(f"Error: {e}")
                log(window, f"Error: {e}")
            finally:
                try:
                    if ssh:
                        ssh.close()
                except Exception:
                    pass

    window.close()

if __name__ == '__main__':
    main()
