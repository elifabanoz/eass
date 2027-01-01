rule EICAR_Test_File
{
    meta:
        confidence = "high"
        category = "test"
    strings:
        $prefix = { 58 35 4F 21 50 25 40 41 50 5B 34 5C 50 5A 58 35 34 28 50 5E 29 37 43 43 29 37 7D 24 }
        $marker = "EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*" ascii
    condition:
        filesize == 68 and $prefix at 0 and $marker at 28
}

rule Injection_API_Strings
{
    meta:
        confidence = "medium"
        category = "process-injection-indicators"
    strings:
        $alloc = "VirtualAllocEx" ascii wide
        $write = "WriteProcessMemory" ascii wide
        $thread = "CreateRemoteThread" ascii wide
    condition:
        uint16(0) == 0x5A4D and all of them
}

rule PowerShell_Download_Execute
{
    meta:
        description = "PowerShell text that downloads content and runs it in memory"
        confidence = "medium"
        category = "script-downloader"
    strings:
        $run1 = /\biex\b/ ascii wide nocase
        $run2 = "Invoke-Expression" ascii wide nocase
        $get1 = ".DownloadString(" ascii wide nocase
        $get2 = ".DownloadData(" ascii wide nocase
        $get3 = "Invoke-WebRequest" ascii wide nocase
        $get4 = "Invoke-RestMethod" ascii wide nocase
        $get5 = /\b(iwr|irm)\s+["'(]?https?:/ ascii wide nocase
        $html1 = "<html" ascii wide nocase
        $html2 = "<!doctype html" ascii wide nocase
    condition:
        filesize < 2MB and uint16(0) != 0x5A4D and
        not (for any of ($html*) : (@ < 1024)) and
        any of ($run*) and any of ($get*)
}

rule PowerShell_Encoded_Command
{
    meta:
        description = "PowerShell started with a long Base64 command"
        confidence = "medium"
        category = "script-obfuscation"
    strings:
        $command = /powershell(\.exe)?["']?\s[^\r\n]{0,200}-e(nc|ncodedcommand|c)?\s+["']?[A-Za-z0-9+\/]{100}/ ascii wide nocase
    condition:
        filesize < 2MB and uint16(0) != 0x5A4D and $command
}

rule WScript_Download_Execute
{
    meta:
        description = "JScript or VBScript that downloads a file, saves it and runs it"
        confidence = "medium"
        category = "script-downloader"
    strings:
        $http1 = "MSXML2.XMLHTTP" ascii wide nocase
        $http2 = "MSXML2.ServerXMLHTTP" ascii wide nocase
        $http3 = "WinHttp.WinHttpRequest" ascii wide nocase
        $save = "ADODB.Stream" ascii wide nocase
        $run1 = "WScript.Shell" ascii wide nocase
        $run2 = "Shell.Application" ascii wide nocase
    condition:
        filesize < 2MB and uint16(0) != 0x5A4D and
        any of ($http*) and $save and any of ($run*)
}

rule PDF_Launch_On_Open
{
    meta:
        description = "PDF with an automatic action and a Launch action"
        confidence = "medium"
        category = "document-auto-action"
    strings:
        $open = /\/(OpenAction|AA)[\s<\[\/0-9]/ ascii
        $launch = /\/S\s*\/Launch\b/ ascii
    condition:
        uint32be(0) == 0x25504446 and $open and $launch
}

rule VBA_AutoExec_Launch
{
    meta:
        description = "VBA macro that runs automatically and starts a program or download"
        confidence = "medium"
        category = "macro-downloader"
    strings:
        $vba = "Attribute VB_" ascii nocase
        $auto = /\b(AutoOpen|Auto_Open|AutoExec|AutoClose|Auto_Close|Document_Open|Document_Close|Workbook_Open|Workbook_BeforeClose)\b/ ascii nocase
        $run1 = /\bShell\s*[("]/ ascii nocase
        $run2 = "WScript.Shell" ascii nocase
        $run3 = "Shell.Application" ascii nocase
        $run4 = "Win32_Process" ascii nocase
        $run5 = "URLDownloadToFile" ascii nocase
        $run6 = "MSXML2." ascii nocase
        $run7 = "WinHttp.WinHttpRequest" ascii nocase
        $run8 = "powershell" ascii nocase
    condition:
        $vba and $auto and any of ($run*)
}

rule OOXML_Remote_Template
{
    meta:
        description = "Office relationship that loads a template from a remote address"
        confidence = "medium"
        category = "document-remote-template"
    strings:
        $type = "/attachedTemplate" ascii nocase
        $target = /Target\s{0,4}=\s{0,4}["'](https?:|\\\\)/ ascii nocase
        $external = /TargetMode\s{0,4}=\s{0,4}["']External["']/ ascii nocase
    condition:
        filesize < 1MB and
        for any i in (1..#type) : (
            $target in (@type[i] - 600..@type[i] + 600) and
            $external in (@type[i] - 600..@type[i] + 600)
        )
}
