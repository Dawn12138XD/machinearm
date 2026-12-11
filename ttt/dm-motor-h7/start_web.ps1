param([int]$port = 8080)

$url = "http://localhost:$port/"
$scriptDir = $PSScriptRoot
Set-Location $scriptDir

# 如果系统安装了 Node.js，优先启动极速异步服务器（支持大文件并行加载与 CORS）
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if ($null -ne $nodeCmd) {
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "[OK] 检测到 Node.js，启动极速 3D 仿真静态服务..." -ForegroundColor Green
    Write-Host "[OK] 访问地址: $url" -ForegroundColor Green
    Write-Host "==========================================================" -ForegroundColor Cyan
    Start-Process "${url}arm_control_panel.html"
    & node "$scriptDir\server.js"
    exit
}

# 备用轻量 PowerShell HttpListener
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add($url)

try {
    $listener.Start()
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "[OK] 7-DOF Robotic Arm Control Panel Server Started!" -ForegroundColor Green
    Write-Host "[OK] URL: $url" -ForegroundColor Green
    Write-Host "[OK] Please use Google Chrome or Microsoft Edge browser." -ForegroundColor Yellow
    Write-Host "==========================================================" -ForegroundColor Cyan

    Start-Process "${url}arm_control_panel.html"

    while ($listener.IsListening) {
        try {
            $context = $listener.GetContext()
            $req = $context.Request
            $resp = $context.Response

            $reqPath = $req.Url.LocalPath.TrimStart('/')
            if ([string]::IsNullOrEmpty($reqPath)) { $reqPath = "arm_control_panel.html" }

            $targetPath = Join-Path $scriptDir $reqPath

            if (Test-Path $targetPath -PathType Leaf) {
                $resp.Headers.Add("Access-Control-Allow-Origin", "*")
                $resp.Headers.Add("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
                $resp.Headers.Add("Access-Control-Allow-Headers", "*")

                if ($targetPath.EndsWith(".html")) {
                    $resp.ContentType = "text/html; charset=utf-8"
                } elseif ($targetPath.EndsWith(".js") -or $targetPath.EndsWith(".mjs")) {
                    $resp.ContentType = "application/javascript; charset=utf-8"
                } elseif ($targetPath.EndsWith(".css")) {
                    $resp.ContentType = "text/css; charset=utf-8"
                } elseif ($targetPath.EndsWith(".stl", [System.StringComparison]::OrdinalIgnoreCase)) {
                    $resp.ContentType = "model/stl"
                } elseif ($targetPath.EndsWith(".urdf") -or $targetPath.EndsWith(".xml")) {
                    $resp.ContentType = "application/xml; charset=utf-8"
                } elseif ($targetPath.EndsWith(".json")) {
                    $resp.ContentType = "application/json; charset=utf-8"
                } else {
                    $resp.ContentType = "application/octet-stream"
                }

                $fs = [System.IO.File]::OpenRead($targetPath)
                $resp.ContentLength64 = $fs.Length

                if ($req.HttpMethod -ne "HEAD") {
                    $fs.CopyTo($resp.OutputStream)
                }
                $fs.Close()
            } else {
                $resp.StatusCode = 404
            }
            $resp.Close()
        } catch {
            # 捕获异常，继续监听
        }
    }
} catch {
    Write-Host "[ERROR] Server error: $_" -ForegroundColor Red
} finally {
    if ($listener -ne $null) {
        $listener.Stop()
    }
}
