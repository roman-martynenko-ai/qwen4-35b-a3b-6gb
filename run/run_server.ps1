# Start llama-server (QF V7 build) for Qwen4-35B-A3B GSQ-RCO IQ3_XXS on a 6 GB RTX 30xx laptop GPU.
# Usage: .\run_server.ps1 -Bin <dir with llama-server.exe> -Model <first .gguf split> [-Port 8080] [-Ctx 131072] [-Threads 12]
#        [-HotPlan <hot plan>] [-RequestSwitch] [-ReasoningBudget 6000]
param(
  [Parameter(Mandatory=$true)][string]$Bin,
  [Parameter(Mandatory=$true)][string]$Model,
  [int]$Port = 8080,
  [int]$Ctx = 131072,
  [int]$Threads = 12,
  [string]$HotPlan = "$PSScriptRoot\..\hot\hot760_baseline.txt",
  [switch]$RequestSwitch,          # benchmark mode: hot760 for short prompts, hot1400 for prompts > 4096 tokens
  [int]$ReasoningBudget = -1       # -1 = unlimited; 4000-8000 keeps agent steps short
)
$ErrorActionPreference = 'Stop'
$envs = [ordered]@{
  QF_SPARSE_DECODE='1'; QF_V3_FUSIONS='1'; QF_CUDA_GRAPH_REPLAY='1'; QF_SHARED_EXPERT_OVERLAP='1'; QF_PINNED_UPLOAD='0'
  QF_QSA_GATHER_SCORE='1'; QF_V4_TRANSITION_POLL='0'; QF_CPU_MMID_NO_PREP_BARRIER='0'; QF_SPARSE_GQA='0'; QF_V5_FA_COMPACT='1'
  QF_V5_GDN_POST='1'; QF_V7_GDN_CONV_STATE='1'; QF_CPU_IQ3S_PAIR='1'; QF_CPU_MMID_IQ_PREFETCH_ROWS='0'
  QF_FIXED_HOT_PLAN=(Resolve-Path $HotPlan).Path; QF_FIXED_HOT_MIB='768'
}
if ($RequestSwitch) {
  # Swaps the GPU expert bank per request. Fastest single long prompts, but a declined/failed swap drops the
  # prompt cache, so multi-turn chats and agents re-prefill everything. Keep it off for interactive use.
  $envs.QF_FIXED_HOT_REQUEST_SWITCH = '1'
  $envs.QF_FIXED_HOT_LONG_PLAN = (Resolve-Path "$PSScriptRoot\..\hot\hot_1400mib.txt").Path
  $envs.QF_FIXED_HOT_LONG_MIB = '1400'
  $envs.QF_FIXED_HOT_LONG_RESERVE_MIB = '850'
  $envs.QF_FIXED_HOT_REQUEST_SHORT_TOKENS = '4096'
}
foreach ($k in $envs.Keys) { [Environment]::SetEnvironmentVariable($k, $envs[$k], 'Process') }
$a = @('-m', $Model, '-a', 'qwen4-35b', '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '-c', "$Ctx",
       '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-b', '2048', '-ub', '512',
       '--load-mode', 'mmap', '--lazy-mode', 'on', '-np', '1', '--jinja', '--no-webui',
       '--n-cpu-moe', '41', '-t', "$Threads", '-tb', "$Threads", '-cram', '0', '-ctxcp', '4',
       '--reasoning', 'on', '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0',
       '--host', '127.0.0.1', '--port', "$Port")
if ($ReasoningBudget -ge 0) { $a += @('--reasoning-budget', "$ReasoningBudget") }
& (Join-Path $Bin 'llama-server.exe') @a
