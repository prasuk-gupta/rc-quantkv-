# Synthesise one WAV with a Windows OneCore voice.
#
# System.Speech (the usual .NET route) only sees the legacy "Desktop" voices, which
# are the flat-sounding ones. The modern OneCore voices -- Mark, Ravi, Heera -- are
# only reachable through WinRT, which needs the async-to-Task bridge below.
#
#   powershell -File speak-onecore.ps1 -Text "hello" -Out out.wav -Voice "Microsoft Mark"
#
# Exits 2 if the voice is unavailable, so callers can fall back to System.Speech.

param(
  [Parameter(Mandatory = $true)][string]$Text,
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Voice = "Microsoft Mark",
  # SSML prosody values. Rate takes a multiplier ("1.1") or a percentage ("+12%").
  # Pitch must be a keyword, a frequency, or a RELATIVE change -- a bare "1.0" is
  # rejected and the whole synthesis call fails, so it is omitted when empty.
  [string]$Rate = "1.08",
  [string]$Pitch = ""
)

$ErrorActionPreference = "Stop"

try {
  Add-Type -AssemblyName System.Runtime.WindowsRuntime

  $asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
      $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
      $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    })[0]

  function Await($op, $type) {
    $m = $asTaskGeneric.MakeGenericMethod($type)
    $t = $m.Invoke($null, @($op))
    $t.Wait(-1) | Out-Null
    $t.Result
  }

  [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media, ContentType = WindowsRuntime] | Out-Null
  [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null

  $synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
  $chosen = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices |
    Where-Object { $_.DisplayName -eq $Voice } | Select-Object -First 1
  if (-not $chosen) {
    Write-Error "voice '$Voice' not found"
    exit 2
  }
  $synth.Voice = $chosen

  # Prosody has to go through SSML -- the WinRT synthesiser exposes no rate property.
  $escaped = [System.Security.SecurityElement]::Escape($Text)
  $pitchAttr = if ($Pitch) { " pitch='$Pitch'" } else { "" }
  $ssml = @"
<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>
<prosody rate='$Rate'$pitchAttr>$escaped</prosody>
</speak>
"@

  $stream = Await ($synth.SynthesizeSsmlToStreamAsync($ssml)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])

  $size = [uint32]$stream.Size
  $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
  Await ($reader.LoadAsync($size)) ([uint32]) | Out-Null
  $bytes = New-Object byte[] $size
  $reader.ReadBytes($bytes)
  $reader.Dispose()
  $stream.Dispose()
  $synth.Dispose()

  [System.IO.File]::WriteAllBytes($Out, $bytes)
  Write-Output "ok $($bytes.Length)"
}
catch {
  Write-Error $_.Exception.Message
  exit 2
}
