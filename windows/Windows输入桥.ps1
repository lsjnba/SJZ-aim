param([string]$Config = (Join-Path $PSScriptRoot "连接配置.json"), [switch]$SelfTest)
$ErrorActionPreference = "Stop"
# Visible, user-started relay of held states only; no text/history logging, no game-process access.
if (-not $SelfTest) { $settings = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json }
$map = @{}
for ($i=0; $i -lt 26; $i++) { $map[[string][char](97+$i)] = 65+$i }
for ($i=0; $i -lt 10; $i++) { $map[[string]$i] = 48+$i }
for ($i=1; $i -le 12; $i++) { $map["f$i"] = 111+$i }
$special = @{space=32; tab=9; esc=27; enter=13; backspace=8; delete=46; home=36; end=35; pageup=33; pagedown=34; left=37; up=38; right=39; down=40; shift=16; ctrl=17; alt=18; cmd=91; "["=219; "]"=221; "\"=220; ";"=186; "'"=222; ","=188; "."=190; "/"=191; '`'=192; "-"=189; "="=187; "mouse.left"=1; "mouse.right"=2; "mouse.middle"=4; "mouse.back"=5; "mouse.forward"=6}
foreach ($key in $special.Keys) { $map[$key]=$special[$key] }
if ($SelfTest) { Write-Output ("Windows input map: " + $map.Count + " supported keys/buttons"); exit 0 }
if ($settings.token -notmatch '^[0-9a-f]{64}$') { throw "Invalid pairing token" }
$address = [Net.IPAddress]::Parse([string]$settings.host)
if ($address.AddressFamily -ne [Net.Sockets.AddressFamily]::InterNetwork) { throw "IPv4 required" }
if ([int]$settings.port -lt 1024 -or [int]$settings.port -gt 65535) { throw "Invalid port" }
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class VisibleInputRelay {
 [DllImport("user32.dll")] public static extern short GetAsyncKeyState(int key);
}
'@
$udp = [Net.Sockets.UdpClient]::new()
$udp.Connect($address,[int]$settings.port)
$hmac = [Security.Cryptography.HMACSHA256]::new([Text.Encoding]::UTF8.GetBytes([string]$settings.token))
$session=[Guid]::NewGuid().ToString("N"); [long]$seq=0
function Send-HeldState([string[]]$down) {
 [string[]]$down = @($down | Where-Object { -not [String]::IsNullOrEmpty($_) })
 [Array]::Sort($down, [StringComparer]::Ordinal)
 [long]$ts=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
 $body=$session+"`n"+$seq.ToString([Globalization.CultureInfo]::InvariantCulture)+"`n"+$ts.ToString([Globalization.CultureInfo]::InvariantCulture)+"`n"+[string]::Join(",",$down)
 $hash=$hmac.ComputeHash([Text.Encoding]::ASCII.GetBytes($body))
 $signature=([BitConverter]::ToString($hash)).Replace("-","").ToLowerInvariant()
 $message=@{v=1;session=$session;seq=$seq;ts=$ts;keys=@($down);mac=$signature} | ConvertTo-Json -Compress -Depth 4
 $bytes=[Text.Encoding]::UTF8.GetBytes($message); [void]$udp.Send($bytes,$bytes.Length)
}
Write-Host "Windows input relay is running in this visible console."
Write-Host "Only current held states are sent to your paired Mac; no input history is saved."
Write-Host "Keep Windows/Mac clocks synchronized. Ctrl+C stops the relay. No administrator rights required."
Write-Host "Standard mouse buttons: left/right/middle/back/forward. Map extra shoulder/DPI buttons to a keyboard key in mouse software."
try {
 while ($true) {
  [string[]]$down=@($map.Keys | Where-Object { ([int][VisibleInputRelay]::GetAsyncKeyState([int]$map[$_]) -band 0x8000) -ne 0 })
  Send-HeldState $down; $seq++; [Threading.Thread]::Sleep(8)
 }
} finally {
 try { $seq++; Send-HeldState @() } catch {}
 $udp.Dispose(); $hmac.Dispose()
}
