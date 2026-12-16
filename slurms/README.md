# Guia Prático de SLURM, Multi-GPU, CPU, Checkpoints e Logs

Este diretório reúne **templates prontos de scripts SLURM** (`slurms/jobs/`) e **exemplos executáveis em PyTorch, scikit-learn e TensorFlow/Keras** (`slurms/examples/`) focados no que realmente importa em clusters HPC (como a workstation `sicret2` e o cluster CISIA):

- Como configurar **CPU multicore**, **1 GPU**, **Multi-GPU (DDP / MirroredStrategy)**, **Job Arrays** e **Pipelines encadeados**.
- Como **sobreviver a pausas, preempção, queda ou limite de tempo (`--time`)** usando **checkpoint atômico + auto-resume + captura de sinal `SIGUSR1`/`SIGTERM`**.
- Como **separar corretamente logs em `.out` (`stdout`) e `.err` (`stderr`)**, sem poluir o arquivo de erro com barras de progresso ou `INFO`.

---

## 1. Estrutura desta pasta

```text
slurms/
├── README.md                                  # Este guia completo
├── jobs/
│   ├── 01_cpu_basico.sh                       # Job CPU-only (scikit-learn / NumPy multicore)
│   ├── 02_single_gpu.sh                       # Job 1 GPU com SIGUSR1 + --requeue + logs separados
│   ├── 03_multi_gpu_ddp.sh                    # Job Multi-GPU (PyTorch DDP torchrun + TF MirroredStrategy + Multi-Node)
│   ├── 04_job_array_seeds.sh                  # Job Array (--array=0-4%2) para 5 seeds / grid search
│   └── 05_encadeamento_pipeline.sh            # Pipeline encadeado CPU -> GPU Treino -> GPU Avaliação
└── examples/
    ├── logging_utils.py                       # Separação limpa INFO->.out / WARNING+->.err + atomic_save + SIGUSR1
    ├── pytorch_ddp_checkpoint.py              # PyTorch 1 GPU & Multi-GPU DDP com checkpoint completo + RNG + resume
    ├── scikit_cpu_checkpoint.py               # scikit-learn CPU multicore com checkpoint por época e por fold (joblib)
    └── tensorflow_multigpu_checkpoint.py      # TensorFlow/Keras Multi-GPU com BackupAndRestore + SIGUSR1 + ModelCheckpoint
```

---

## 2. Comandos Essenciais do SLURM (Cola Rápida)

| Comando | O que faz | Exemplo |
| :--- | :--- | :--- |
| **`sinfo`** | Lista partições, nós, CPUs, RAM e GPUs disponíveis | `sinfo -o "%P %a %l %D %t %c %m %G"` |
| **`sbatch`** | Submete um script `.sh` para a fila | `sbatch slurms/jobs/02_single_gpu.sh` |
| **`sbatch --parsable`** | Submete e devolve só o número do Job ID (ótimo p/ scripts) | `JID=$(sbatch --parsable script.sh)` |
| **`squeue`** | Mostra jobs rodando (`R`) e na fila (`PD`) | `squeue -u $USER -o "%.8i %.24j %.8T %.10M %.18E %.12R"` |
| **`scancel`** | Cancela 1 job, vários jobs ou todos os seus jobs | `scancel 752` ou `scancel -u $USER` ou `scancel --state=PENDING -u $USER` |
| **`scontrol show job`** | Inspeciona detalhes completos (comando, GPU alocada, motivo de espera) | `scontrol show job 752` |
| **`sacct`** | Histórico de jobs concluídos/falhos, tempo gasto e pico de RAM | `sacct -j 752 --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode` |
| **`srun --pty bash`** | Abre um terminal interativo com GPU/CPU alocada (para debug) | `srun --partition=dev --gres=gpu:1 --cpus-per-task=4 --mem=16G --pty bash` |

---

## 3. Como Configurar Recursos no Cabeçalho `#SBATCH`

### 3.1 Diretivas mais usadas
```bash
#SBATCH --job-name=meu_treino           # Nome curto que aparece no squeue (%x nos logs)
#SBATCH --partition=dev                 # Fila/partição (verifique com `sinfo`)
#SBATCH --nodes=1                       # Quantos servidores (nós)
#SBATCH --ntasks=1                      # Quantos processos MPI/srun (1 p/ Python normal ou torchrun)
#SBATCH --cpus-per-task=6               # Núcleos de CPU para o processo (DataLoader num_workers / n_jobs)
#SBATCH --mem=28G                       # Memória RAM total no nó (ou --mem-per-cpu=4G)
#SBATCH --gres=gpu:1                    # Quantas GPUs (gpu:1, gpu:2, ou gpu:rtx3090:2)
#SBATCH --time=12:00:00                 # Tempo máximo (DD-HH:MM:SS ou HH:MM:SS)
#SBATCH --output=logs/%x_%j.out         # Saída padrão (stdout) -> %x=job-name, %j=job-id
#SBATCH --error=logs/%x_%j.err          # Saída de erro (stderr)
```

### 3.2 Regras de Ouro para CPU (`--cpus-per-task`)
- **Nunca use `n_jobs=-1` no scikit-learn dentro do SLURM!** Em um nó com 64 CPUs onde você pediu `--cpus-per-task=8`, `n_jobs=-1` pode tentar usar as 64 CPUs e degradar o nó (ou ser morto pelo cgroup).
- Sempre leia **`SLURM_CPUS_PER_TASK`** e trave as bibliotecas BLAS/OpenMP no script `.sh`:
  ```bash
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
  export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
  export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
  export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
  ```
- Em **PyTorch DataLoader**: use `num_workers = min(SLURM_CPUS_PER_TASK - 1, 8)`.

### 3.3 Regras de Ouro para Multi-GPU (`--gres=gpu:2` ou mais)
- **Não use `nn.DataParallel` (obsoleto e lento por causa do GIL).** Use **`DistributedDataParallel` (DDP)** via **`torchrun`**:
  ```bash
  #SBATCH --nodes=1
  #SBATCH --ntasks=1
  #SBATCH --gres=gpu:2
  #SBATCH --cpus-per-task=12   # ex.: 6 CPUs por GPU

  torchrun --standalone --nproc_per_node=2 slurms/examples/pytorch_ddp_checkpoint.py
  ```
- **Regra do `batch_size` em Multi-GPU:**
  - No **PyTorch DDP**, o `batch_size` do `DataLoader` é **por GPU** (`batch_global = batch_size * world_size`).
  - No **TensorFlow `MirroredStrategy`**, o `batch_size` do `tf.data.Dataset` é **GLOBAL** (dividido automaticamente entre as GPUs).
- **Regra de salvar/logar em Multi-GPU:** somente o **`rank 0`** (`is_main_process`) salva checkpoints, grava CSVs e imprime logs — caso contrário, 2 processos escrevem no mesmo arquivo ao mesmo tempo e corrompem o checkpoint!
- **Não fixe `CUDA_VISIBLE_DEVICES=0,1` manualmente no script SLURM!** O próprio SLURM define `CUDA_VISIBLE_DEVICES` com as GPUs exclusivas do seu job. Dentro do seu processo, as GPUs alocadas sempre aparecem renumeradas como `cuda:0`, `cuda:1`, ...

---

## 4. Como Sobreviver a Pausas, Timeout e Preempção no SLURM

Em clusters compartilhados (como o CISIA), um job pode ser **pausado/interrompido** por limite de tempo (`--time`), preempção ou manutenção. Para **nunca perder horas de treino**, combine **4 mecanismos**:

1. **Aviso antecipado do SLURM (`--signal`):**
   ```bash
   #SBATCH --signal=B:USR1@120   # Envia SIGUSR1 120 segundos antes do fim do --time
   #SBATCH --requeue             # Permite que o SLURM recoloque o job na fila se for preemptado
   ```
   > O prefixo `B:` envia o sinal para o **shell do script** (`bash`), que captura com `trap` e repassa para o processo filho em Python (rodando em background com `wait`). Veja [02_single_gpu.sh](jobs/02_single_gpu.sh).

2. **Gravação atômica (nunca corrompe o arquivo):**
   Se o job morrer no meio de um `torch.save(ckpt, "last.ckpt")`, o arquivo fica truncado e irrecuperável. Sempre salve em um arquivo temporário **no mesmo disco** e faça rename atômico:
   ```python
   tmp_path = path.with_suffix(path.suffix + ".tmp")
   torch.save(state, tmp_path)
   os.replace(tmp_path, path)  # operação atômica no POSIX/Linux!
   ```
   *(Em NFS instável, como no CISIA, escrever em `/tmp` e mover para o destino final ou usar `atomic_save` de [logging_utils.py](examples/logging_utils.py) evita erros `iostream`.)*

3. **Checkpoint completo (não só os pesos do modelo!):**
   - `best.ckpt` / `best.keras` → guarda só o **melhor modelo** de validação (para inferência/teste final).
   - `last.ckpt` → guarda **tudo** para retomar exatamente de onde parou:
     - `epoch` (próxima época a executar)
     - `model_state_dict` (em DDP: `model.module.state_dict()`)
     - `optimizer_state_dict` e `scheduler_state_dict`
     - `scaler_state_dict` (se usar FP16)
     - `best_metric` e contador de `early_stopping`
     - **Estados de aleatoriedade (`rng_state`)**: `random`, `numpy`, `torch` e `torch.cuda`!

4. **Auto-resume na inicialização:**
   Ao subir, o script checa automaticamente se `checkpoints/last.ckpt` existe. Se existir, recarrega tudo e continua da época `start_epoch = ckpt["epoch"] + 1`. Basta rodar **`sbatch` de novo no mesmo script** (ou deixar o `--requeue` reiniciar) que ele retoma sozinho!

---

## 5. Boas Práticas de Logs: Separando `.out` (`stdout`) e `.err` (`stderr`)

Um erro clássico no Python é usar `logging.basicConfig()` padrão — **o `StreamHandler` padrão do Python escreve TUDO (`INFO` inclusive) em `stderr` (`.err`)!** Com isso, o `.err` vira um muro de texto misturando épocas normais com erros reais, e fica difícil achar falhas com `grep`.

### O jeito certo (implementado em [logging_utils.py](examples/logging_utils.py)):
1. **No script SLURM:**
   ```bash
   mkdir -p logs
   #SBATCH --output=logs/%x_%j.out
   #SBATCH --error=logs/%x_%j.err
   ```
   - `%x` = nome do job (`--job-name`)
   - `%j` = ID do job (em Job Arrays, use `%A_%a` = ID do array + índice da tarefa!)
   - Sempre rode Python com **`python -u`** (ou `export PYTHONUNBUFFERED=1`) para ver os logs em tempo real com `tail -f`, sem ficar preso em buffer!

2. **Dentro do Python (`setup_slurm_logging`):**
   - **`stdout` (`.out`)** recebe **somente `DEBUG` e `INFO`**: cabeçalho do experimento, hiperparâmetros, progresso de épocas/steps, métricas de validação/teste, salvamento de checkpoints.
   - **`stderr` (`.err`)** recebe **somente `WARNING`, `ERROR`, `CRITICAL` e `Traceback`**: avisos de NaN, sinal `SIGUSR1` recebido, OOM, exceções.
   - Resultado: **se o `.err` estiver vazio (0 bytes), o job rodou 100% limpo!**

3. **Cuidado com `tqdm` e TensorFlow:**
   - Em SLURM (sem terminal interativo), desative a barra do `tqdm` (`disable=not sys.stdout.isatty()`) e logue marcos de 25% / 50% / 75% / 100% no `.out`!
   - No TensorFlow, defina `export TF_CPP_MIN_LOG_LEVEL=2` para silenciar dezenas de linhas informativas do C++ que iriam para o `.err`.

4. **Monitorando logs na prática:**
   ```bash
   # Acompanhar progresso normal em tempo real
   tail -f logs/meu_treino_752.out

   # Verificar rapidamente se ALGUM job teve erro real
   grep -lE "ERROR|Traceback|CUDA out of memory|Killed" logs/*.err
   ```

---

## 6. Testando os Exemplos Localmente (sem SLURM)

Todos os 3 exemplos em `slurms/examples/` também rodam direto no terminal (fazem fallback automático para CPU se não houver GPU):

```bash
# 1. PyTorch (1 GPU ou CPU) com auto-resume + logs separados em .out e .err
python -u slurms/examples/pytorch_ddp_checkpoint.py --epochs 4 --ckpt-dir /tmp/demo_pt \
    1> /tmp/demo_pt.out 2> /tmp/demo_pt.err

# 2. PyTorch Multi-GPU (DDP com 2 GPUs)
torchrun --standalone --nproc_per_node=2 slurms/examples/pytorch_ddp_checkpoint.py \
    --epochs 4 --ckpt-dir /tmp/demo_pt_ddp

# 3. scikit-learn CPU multicore com checkpoint por época e por fold
python -u slurms/examples/scikit_cpu_checkpoint.py --epochs 6 --n-splits 3 --ckpt-dir /tmp/demo_sk \
    1> /tmp/demo_sk.out 2> /tmp/demo_sk.err

# 4. TensorFlow / Keras (1 GPU ou Multi-GPU MirroredStrategy) com BackupAndRestore
python -u slurms/examples/tensorflow_multigpu_checkpoint.py --epochs 4 --ckpt-dir /tmp/demo_tf \
    1> /tmp/demo_tf.out 2> /tmp/demo_tf.err
```

*(Dica: rode o mesmo comando duas vezes apontando para o mesmo `--ckpt-dir`, ou envie `kill -USR1 <PID>` no meio da execução, para ver o salvamento de emergência e o **auto-resume** funcionando na prática!)*
