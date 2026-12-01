#Requires -Version 5.1
# Cube bundles -> CMake/Ninja -> ELF -> ST-Link SWD -> verify -> reset.
[CmdletBinding(DefaultParameterSetName = 'Flash')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Build')]
    [switch]$BuildOnly,
    [Parameter(Mandatory, ParameterSetName = 'Probe')]
    [switch]$ProbeOnly,
    [Parameter(ParameterSetName = 'Build')]
    [Parameter(ParameterSetName = 'Flash')]
    [switch]$Rebuild,
    [Parameter(ParameterSetName = 'Flash')]
    [Parameter(ParameterSetName = 'Probe')]
    [ValidatePattern('^[a-zA-Z0-9_-]+$')]
    [string]$StLinkSerial,
    [Parameter(ParameterSetName = 'Flash')]
    [Parameter(ParameterSetName = 'Probe')]
    [ValidateRange(1, 2147483647)]
    [int]$SwdFrequencyKHz = 400,
    [Parameter(ParameterSetName = 'Flash')]
    [Parameter(ParameterSetName = 'Probe')]
    [ValidateSet('UR', 'NORMAL', 'HOTPLUG')]
    [string]$ConnectionMode = 'UR'
)

$ErrorActionPreference = 'Stop'

function Find-CubeTool([string]$Package, [string]$ExeName) {
    $roots = @($env:CUBE_BUNDLE_PATH, (Join-Path $env:LOCALAPPDATA 'stm32cube\bundles'))
    foreach ($root in $roots) {
        if (-not $root) { continue }
        $packageDir = Join-Path $root $Package
        if (-not (Test-Path -LiteralPath $packageDir -PathType Container)) { continue }
        $versions = Get-ChildItem -LiteralPath $packageDir -Directory |
            Where-Object Name -Match '^\d+(?:\.\d+){1,3}(?:\+st\.\d+)?$' |
            Sort-Object -Descending -Property {
                [version]($_.Name -split '\+')[0]
            }, {
                [int]($_.Name -replace '^.*?(?:\+st\.(\d+))?$', '$1')
            }
        foreach ($version in $versions) {
            $tool = Join-Path $version.FullName "bin\$ExeName"
            if (Test-Path -LiteralPath $tool -PathType Leaf) { return $tool }
        }
    }
    throw "Missing $ExeName. Install the '$Package' bundle in the STM32Cube VS Code extension or set CUBE_BUNDLE_PATH."
}

function Invoke-CubeProgrammer([string]$Executable, [string[]]$Arguments) {
    # Windows PowerShell can wrap native stderr as ErrorRecord objects.
    $ErrorActionPreference = 'Continue'
    $lines = & $Executable @Arguments 2>&1
    $code = $LASTEXITCODE
    $output = ($lines | ForEach-Object { $_.ToString() }) -join [Environment]::NewLine
    Write-Host $output
    [pscustomobject]@{ Code = $code; Output = $output }
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\dm-motor-h7-build-flash')
$locked = $false
try {
    try { $locked = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'Another dm-motor-h7 build or flash is already running.' }

    if (-not $ProbeOnly) {
        $cmake = Find-CubeTool 'cmake' 'cmake.exe'
        $ninja = Find-CubeTool 'ninja' 'ninja.exe'
        $gcc = Find-CubeTool 'gnu-tools-for-stm32' 'arm-none-eabi-gcc.exe'
        $build = Join-Path $PSScriptRoot 'build\local-flash'
        $configureArgs = @('--preset', 'stm32h723', '-S', $PSScriptRoot, '-B', $build,
            "-DCMAKE_MAKE_PROGRAM=$ninja", "-DARM_GCC=$gcc")
        if ($Rebuild) { $configureArgs += '--fresh' }
        & $cmake @configureArgs
        if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed (exit $LASTEXITCODE)." }
        & $cmake --build $build
        if ($LASTEXITCODE -ne 0) { throw "Firmware build failed (exit $LASTEXITCODE)." }
        $elf = Join-Path $build 'dm_motor_h7.elf'
        if (-not (Test-Path -LiteralPath $elf -PathType Leaf)) { throw "Firmware ELF missing: $elf" }
        Write-Host "Firmware ready: $elf"
    }
    if ($BuildOnly) { exit 0 }

    $programmer = Find-CubeTool 'programmer' 'STM32_Programmer_CLI.exe'
    $list = Invoke-CubeProgrammer $programmer @('-l', 'st-link')
    if ($list.Code -ne 0) { throw "ST-Link enumeration failed (exit $($list.Code))." }
    $serials = @([regex]::Matches($list.Output, '(?im)^\s*ST-LINK SN\s*:\s*([a-z0-9_-]+)\s*$') |
        ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
    if ($serials.Count -eq 0) { throw 'No usable ST-Link probe was found.' }
    if (-not $StLinkSerial) {
        if ($serials.Count -ne 1) { throw 'Multiple ST-Link probes detected. Run again with -StLinkSerial.' }
        $StLinkSerial = $serials[0]
    }
    if ($StLinkSerial -notin $serials) { throw "ST-Link serial $StLinkSerial is absent from the probe list." }

    $connectArgs = @('-c', 'port=SWD', "sn=$StLinkSerial", "mode=$ConnectionMode", "freq=$SwdFrequencyKHz")
    if ($ConnectionMode -eq 'UR') { $connectArgs += 'reset=HWrst' }
    $target = Invoke-CubeProgrammer $programmer $connectArgs
    if ($target.Code -ne 0) {
        throw "SWD connection failed (exit $($target.Code)). Check target power, SWDIO, SWCLK, GND and NRST for UR mode."
    }
    if ($target.Output -notmatch '(?im)^\s*Device ID\s*:\s*0x0*483\b') {
        throw 'Expected STM32H72x/STM32H73x device ID 0x483. Flash was skipped.'
    }
    Write-Host 'Target family confirmed (0x483).'
    if ($ProbeOnly) { exit 0 }

    $flash = Invoke-CubeProgrammer $programmer ($connectArgs + @('-w', $elf, '-v'))
    if ($flash.Code -ne 0 -or $flash.Output -notmatch '(?i)Download verified successfully') {
        throw "Flash did not complete with verified data (exit $($flash.Code))."
    }
    $reset = Invoke-CubeProgrammer $programmer ($connectArgs + '-rst')
    if ($reset.Code -ne 0 -or $reset.Output -notmatch '(?i)(Software|Hard) reset is performed') {
        throw "Flash verified, but reset was not confirmed (exit $($reset.Code))."
    }
    Write-Host "Flash verified and target reset: $StLinkSerial"
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
} finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
