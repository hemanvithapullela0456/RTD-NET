# copy_imagenet_local.ps1 -- wait for the Google Drive mount (G:) to come back,
# then copy the shuffled ImageNet parquet shards to the internal disk, so the
# pretrain no longer depends on the network. Read-only on G:; writes only
# C:\data\imagenet1k_256_shuf. Safe to re-run: robocopy skips finished files.
$src = "G:\imagenet1k_256_shuf"
$dst = "C:\data\imagenet1k_256_shuf"
$log = "E:\RTD-Net\runs\imagenet_copy.log"
# UTF-8, not Tee-Object's UTF-16 default, so grep-based monitors can read it
function Say($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Out-File -FilePath $log -Append -Encoding utf8 }

Say "waiting for $src"
while (-not (Test-Path $src)) { Start-Sleep -Seconds 60 }
Say "source is back; copying to $dst"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
for ($pass = 1; $pass -le 20; $pass++) {
    # /Z restartable mode survives a drive blip mid-file; /R /W retry reads
    robocopy $src $dst *.parquet /Z /R:30 /W:20 /NP /NFL /NDL /LOG+:"$log.robocopy" | Out-Null
    $n = (Get-ChildItem $dst -Filter *.parquet).Count
    $sizeOk = ((Get-ChildItem $src -Filter *.parquet -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum -eq
               (Get-ChildItem $dst -Filter *.parquet | Measure-Object Length -Sum).Sum)
    Say "pass $pass : $n of 128 shards present, sizes match = $sizeOk"
    if ($n -eq 128 -and $sizeOk) { Say "COPY COMPLETE"; exit 0 }
    while (-not (Test-Path $src)) { Start-Sleep -Seconds 60 }
    Start-Sleep -Seconds 30
}
Say "COPY FAILED after 20 passes"
exit 1
