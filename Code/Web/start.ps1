# Host the KeyForge website on this PC.
#
#   powershell -ExecutionPolicy Bypass -File start.ps1            # only this PC can open it
#   powershell -ExecutionPolicy Bypass -File start.ps1 -Lan       # people on your Wi-Fi/network too
#   powershell -ExecutionPolicy Bypass -File start.ps1 -Public    # anyone, at https://jazzweller.github.io/keyforge/
#   ... -Target 50                                                # fill the PC to 50% instead of 60%
#
# -Public opens a free Cloudflare link to this PC (it changes every time) and puts it in the GitHub page
# (the -Page folder, a clone of github.com/JazzWeller/keyforge), which sends players on to it.
#
# Ctrl+C stops everything.

param([switch]$Lan, [switch]$Public, [int]$Port = 8080, [double]$Target = 60,
      [string]$Page = (Join-Path $env:USERPROFILE "Documents\keyforge-page"),
      [string]$PageUrl = "https://jazzweller.github.io/keyforge/")

$ErrorActionPreference = "Stop"
$tunnel = $null
$published = $false

# Put the game's current address in the GitHub page (or clear it with $null). Never stops the site.
function Publish-Link([string]$url) {
    if (-not (Test-Path (Join-Path $Page ".git"))) {
        Write-Host "No GitHub page folder at $Page, so the GitHub address won't find the game." -ForegroundColor Yellow
        return $false
    }
    try {
        $json = if ($url) { "{`"url`": `"$url`"}" } else { '{"url": null}' }
        [IO.File]::WriteAllText((Join-Path $Page "link.json"), $json + "`n")
        & git -C $Page add link.json
        & git -C $Page diff --cached --quiet
        if ($LASTEXITCODE -ne 0) {
            & git -C $Page commit -q -m $(if ($url) { "Game is up" } else { "Game is down" })
            & git -C $Page push -q origin main
            if ($LASTEXITCODE -ne 0) { throw "git push failed" }
        }
        return $true
    } catch {
        Write-Host "Couldn't update the GitHub page: $_" -ForegroundColor Yellow
        return $false
    }
}

if ($Public) {
    $cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
    if (-not $cf) { $cf = Join-Path ${env:ProgramFiles(x86)} "cloudflared\cloudflared.exe" }
    if (-not (Test-Path $cf)) { throw "-Public needs cloudflared. Install it with: winget install Cloudflare.cloudflared" }
}
$hostAddr = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
try {
    if ($Public) {
        # A tunnel left over from a start whose window was closed (so the cleanup below never ran) is useless now:
        # it points at no server, and it keeps its log open.
        Get-CimInstance Win32_Process -Filter "Name='cloudflared.exe'" |
            Where-Object { $_.CommandLine -match "--url http://127\.0\.0\.1:$Port( |$)" } |
            ForEach-Object { Write-Host "Stopping an old tunnel left running (process $($_.ProcessId))."; Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        $log = Join-Path $env:TEMP "kf-tunnel-$PID.log"  # this run's own log, so an old locked one never matters
        Get-ChildItem (Join-Path $env:TEMP "kf-tunnel*.log") -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
        # A free throwaway link. Visitors reach the site through Cloudflare, so no router setup, and this PC's address stays hidden.
        $tunnel = Start-Process $cf -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port") -RedirectStandardError $log -PassThru -WindowStyle Hidden
        $link = $null
        for ($i = 0; $i -lt 60 -and -not $link; $i++) {
            Start-Sleep -Milliseconds 500
            $m = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($m) { $link = $m.Matches[0].Value }
        }
        if (-not $link) { throw "the tunnel didn't start; see $log" }
        $published = Publish-Link $link
        if ($published) {
            Write-Host "Players go to: $PageUrl" -ForegroundColor Green
            Write-Host "(GitHub takes about a minute to update it. Direct link for now: $link)"
        } else {
            Write-Host "Share this link: $link" -ForegroundColor Green
        }
    }
    if ($Lan) {
        $ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.PrefixOrigin -in "Dhcp", "Manual" -and $_.IPAddress -notlike "169.*" } | ForEach-Object { "http://$($_.IPAddress):$Port" }
        Write-Host "On your network, open: $($ips -join '  or  ')" -ForegroundColor Green
        Write-Host "If Windows asks, allow Python on private networks."
    }
    Push-Location $PSScriptRoot
    $extra = if ($Public) { @("--away-url", $PageUrl) } else { @() }  # open pages go to the GitHub page when the site stops
    try { & python -u server.py --host $hostAddr --port $Port --target $Target @extra } finally { Pop-Location }
}
finally {
    if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue }
    if ($published) { [void](Publish-Link $null) }  # the page then says the game is offline
}
