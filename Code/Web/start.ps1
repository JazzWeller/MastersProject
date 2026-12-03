# Host the KeyForge website on this PC.
#
#   powershell -ExecutionPolicy Bypass -File start.ps1            # only this PC can open it
#   powershell -ExecutionPolicy Bypass -File start.ps1 -Lan       # people on your Wi-Fi/network too
#   powershell -ExecutionPolicy Bypass -File start.ps1 -Public    # anyone with the link (needs cloudflared)
#   ... -Target 50                                                # fill the PC to 50% instead of 60%
#
# Ctrl+C stops everything.

param([switch]$Lan, [switch]$Public, [int]$Port = 8080, [double]$Target = 60)

$ErrorActionPreference = "Stop"
$tunnel = $null
if ($Public) {
    $cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
    if (-not $cf) { throw "-Public needs cloudflared. Install it with: winget install Cloudflare.cloudflared   (then open a new window)" }
}
$hostAddr = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
try {
    if ($Public) {
        # A free throwaway link; it changes every time. Visitors reach the site through Cloudflare, so no router setup.
        $log = Join-Path $env:TEMP "kf-tunnel.log"
        if (Test-Path $log) { Remove-Item $log -Force }
        $tunnel = Start-Process $cf -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port") -RedirectStandardError $log -PassThru -WindowStyle Hidden
        $link = $null
        for ($i = 0; $i -lt 60 -and -not $link; $i++) {
            Start-Sleep -Milliseconds 500
            $m = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($m) { $link = $m.Matches[0].Value }
        }
        if (-not $link) { throw "the tunnel didn't start; see $log" }
        Write-Host "Share this link: $link" -ForegroundColor Green
    }
    if ($Lan) {
        $ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.PrefixOrigin -in "Dhcp", "Manual" -and $_.IPAddress -notlike "169.*" } | ForEach-Object { "http://$($_.IPAddress):$Port" }
        Write-Host "On your network, open: $($ips -join '  or  ')" -ForegroundColor Green
        Write-Host "If Windows asks, allow Python on private networks."
    }
    Push-Location $PSScriptRoot
    try { & python -u server.py --host $hostAddr --port $Port --target $Target } finally { Pop-Location }
}
finally {
    if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue }
}
