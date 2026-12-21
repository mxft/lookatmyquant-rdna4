param(
    [Parameter(Position = 0)]
    [string]$Prompt = "",
    [ValidateSet("chat", "generate", "serve", "info")]
    [string]$Command = "chat",
    [string]$ModelDir = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB",
    [string]$MtpDir = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp",
    [string]$Venv = '$HOME/lamq-rocm-venv',
    [string]$GlobalKv = "auto",
    [int]$PleRamMb = 8192,
    [int]$MaxTokens = 1024,
    [switch]$WithMtp,
    [switch]$Stats,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$argsList = @($Command, $ModelDir)
if ($Command -ne "info") {
    $argsList += @("--device", "cuda", "--global-kv", $GlobalKv, "--ple-ram-mb", "$PleRamMb")
    if ($WithMtp -and $MtpDir) {
        $argsList += @("--drafter", $MtpDir)
    } else {
        $argsList += "--no-mtp"
    }
}
if ($Command -eq "generate") {
    if ($Prompt) { $argsList += @("-p", $Prompt) }
    $argsList += @("--max-tokens", "$MaxTokens")
}
if ($Stats -and $Command -in @("generate", "chat")) { $argsList += "--stats" }
if ($ExtraArgs) { $argsList += $ExtraArgs }

$escaped = ($argsList | ForEach-Object { "'" + ($_ -replace "'", "'\''") + "'" }) -join " "
$cmd = "export HSA_ENABLE_DXG_DETECTION=1 PYTORCH_ROCM_ARCH=gfx1201 LAMQ_QWEN4_HOST_KV_STAGED=1; source `"$Venv/bin/activate`"; lamq " + $escaped
wsl.exe -e bash -c $cmd
