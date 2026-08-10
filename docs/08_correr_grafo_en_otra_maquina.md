# 08 — Correr el grafo de conocimiento en otra máquina (sin Claude Code)

Guía autocontenida para levantar el entorno y lanzar `construir-grafo` sobre
el corpus completo en una máquina distinta a la que desarrolló el pipeline
(p. ej. un computador de universidad sin acceso a Claude Code). Sigue los
pasos en orden; cada uno indica cómo verificar que salió bien antes de pasar
al siguiente.

## 0. Qué necesitas tener a mano

- La URL del repo: `https://github.com/JavicR22/preprocesamientoCODEFEST.git`
- Los 3 archivos de chunks de la máquina original, copiados por USB/red (no
  van por git — superan el límite de 100MB de GitHub y son artefactos
  regenerables, ver `.gitignore`):
  - `preprocessing/data/chunks_F1.jsonl` (~238MB)
  - `preprocessing/data/chunks_F2.jsonl` (~54MB)
  - `preprocessing/data/chunks_F3.jsonl` (~43MB)

## 1. Prerrequisitos

- Python 3.11 o superior: `python --version`
- Git: `git --version`
- Driver NVIDIA instalado: `nvidia-smi` — debe mostrar la GPU y una "CUDA
  Version" (ese número es el máximo que soporta el *driver*, no la versión
  exacta que hay que instalar, pero orienta el paso 3).

## 2. Clonar y crear el entorno virtual

```
git clone https://github.com/JavicR22/preprocesamientoCODEFEST.git
cd preprocesamientoCODEFEST/preprocessing
python -m venv .venv
```

Activar el entorno:

- **Windows (PowerShell)**: `.venv\Scripts\Activate.ps1`
  (si da error de política de ejecución: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
  y reintentar)
- **Linux/Mac**: `source .venv/bin/activate`

Instalar dependencias, incluido el extra `grafo`:

```
pip install -e ".[grafo]"
```

Esto instala `gliner`, `networkx`, y `torch` (build CPU por defecto — se
reemplaza en el paso siguiente).

## 3. Instalar torch con soporte CUDA

Ir a **https://pytorch.org/get-started/locally/**, seleccionar: Stable /
tu sistema operativo / Pip / Python / la versión de CUDA más alta que el
sitio ofrezca que no supere lo que reportó `nvidia-smi` en el paso 1. Copiar
el comando que da la página — va a verse parecido a:

```
pip install torch --index-url https://download.pytorch.org/whl/cuXXX
```

(En la máquina de referencia, GTX 1650, se usó `torch==2.6.0` con el índice
`cu124` — en la máquina nueva probablemente sea un número distinto, no lo
copies a ciegas.)

**Verificar que quedó bien** antes de seguir:

```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Debe imprimir `True` y el nombre de la GPU. Si dice `False`, la instalación
de CUDA no quedó bien — revisar que la versión de CUDA instalada sea
compatible con el driver antes de continuar (no tiene sentido calibrar ni
lanzar la corrida sin esto en `True`).

## 4. Copiar los chunks

Copiar los 3 archivos listados en el paso 0 a la misma ruta relativa acá:

```
preprocessing/data/chunks_F1.jsonl
preprocessing/data/chunks_F2.jsonl
preprocessing/data/chunks_F3.jsonl
```

## 5. Configurar `config.yaml`

Abrir `preprocessing/config.yaml`, buscar la sección `grafo:` al final, y
dejarla así (el `tamano_lote` se ajusta en el paso 6, este es solo el punto
de partida):

```yaml
grafo:
  modelo_ner: "urchade/gliner_multi-v2.1"
  umbral_confianza: 0.4
  device: "cuda"
  tamano_lote: 1
```

## 6. Calibrar `tamano_lote` — no copiar el valor de otra máquina sin medir

En la GTX 1650 de referencia, `tamano_lote: 8` resultó **más lento** que
`1` (ver `docs/07_grafo_conocimiento.md §7`) porque la GPU tenía poca VRAM.
En una GPU distinta el resultado puede ser el opuesto. Medir en esta
máquina:

```
python -m preprocessing.cli construir-grafo --fenomeno 3 --limite-chunks 500 --no-reanudar
```

Anotar el tiempo que tarda (el comando lo imprime al final, o cronometrarlo
aparte). Luego repetir con un lote más grande:

```yaml
grafo:
  tamano_lote: 8
```

```
python -m preprocessing.cli construir-grafo --fenomeno 3 --limite-chunks 500 --no-reanudar
```

Comparar los dos tiempos y dejar en `config.yaml` el valor de `tamano_lote`
que haya sido más rápido (probar también 16 o 32 si la GPU tiene bastante
VRAM libre, con el mismo procedimiento).

## 7. Limpiar los restos de la calibración

El paso 6 dejó un `grafo.graphml`/`grafo_manifest.jsonl` parciales de la
calibración (solo 500 chunks de F3). Borrarlos antes de la corrida real:

```
rm -r data/grafo data/grafo_manifest.jsonl
```

(PowerShell: `Remove-Item -Recurse -Force data\grafo, data\grafo_manifest.jsonl`)

## 8. Lanzar la corrida completa

```
python -m preprocessing.cli construir-grafo
```

Sin `--fenomeno` ni `--limite-chunks` corre los tres fenómenos completos.
Esto puede tardar **varias horas** (en la GTX 1650 la proyección medida fue
del orden de 32 horas para todo el corpus — en una GPU más potente
debería ser bastante menos, pero solo el paso 6 en esta máquina te da un
número real).

Para que no se corte si cierras la terminal o se bloquea la sesión:

- **Más simple**: dejar la terminal abierta y desactivar la suspensión
  automática de la máquina (Configuración de energía en Windows: "Nunca"
  para suspender mientras está conectada a la corriente).
- **En segundo plano (PowerShell)**:
  ```powershell
  Start-Process -NoNewWindow -FilePath ".venv\Scripts\python.exe" `
    -ArgumentList "-m","preprocessing.cli","construir-grafo" `
    -RedirectStandardOutput "grafo_log.txt" -RedirectStandardError "grafo_log_err.txt"
  ```
  Revisar avance con `Get-Content grafo_log.txt -Tail 20 -Wait`.

## 9. Si se corta a medias — no reprocesar desde cero

El pipeline exporta `data/grafo/grafo.graphml` y actualiza
`data/grafo_manifest.jsonl` cada 2000 chunks (`--punto-control-cada`, ver
`docs/07_grafo_conocimiento.md §9`). Si el proceso se interrumpe por
cualquier motivo, **correr exactamente el mismo comando del paso 8 de
nuevo** — reanuda automáticamente desde donde quedó, sin repetir el NER ya
hecho (que es la parte cara).

## 10. Verificar que terminó

Correr el mismo comando una vez más:

```
python -m preprocessing.cli construir-grafo
```

Si ya está completo, debe correr casi instantáneo (todo estaba en el
manifest) y reportar algo como:

```
Chunks omitidos por reanudación: <total de chunks del corpus>
Chunks procesados en esta corrida: 0
Errores: 0
```

## 11. Traer el resultado de vuelta

El archivo final es `data/grafo/grafo.graphml`. Revisar su tamaño:

- **Si pesa menos de 100MB**: se puede hacer `git add`, commit y push
  directo (a diferencia de los chunks de entrada, este si cabe en git si el
  tamaño lo permite).
- **Si pesa más de 100MB**: copiarlo por USB/red igual que los chunks del
  paso 4 — GitHub rechaza archivos individuales de más de 100MB.
