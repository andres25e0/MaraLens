; Instalador de un solo clic: al abrirlo instala MaraLens, crea los accesos directos y abre la
; aplicación, sin pantallas intermedias. Con /S (silencioso) o /P (solo progreso) se comporta como
; cualquier instalador de Tauri y no abre la aplicación, salvo que se añada /R.

ShowInstDetails nevershow

; Se ejecuta después de .onInit y antes de la primera pantalla; nunca en modo silencioso.
!define MUI_CUSTOMFUNCTION_GUIINIT OneClickInit

; Tamaño de RM_PROCESS_INFO; empieza por el identificador del proceso.
!define RM_PROCESS_INFO_SIZE 668
!define RM_MAX_PROCESSES 8

; Tauri inserta esta macro fuera de cualquier función, cuando sus variables ya existen.
!macro NSIS_HOOK_PREFINISHPAGE
  Var OneClick
  Var RunningApps
  Var CloseApps

  ; Cuenta en $RunningApps los procesos de la aplicación instalada. Con $CloseApps = 1 les pide
  ; además que se cierren, igual que el botón X de su ventana.
  Function CheckRunningApps
    StrCpy $RunningApps 0
    !insertmacro RestartManager_StartSession $RestartManagerSession
    ${If} $RestartManagerSession != ""
      !insertmacro RestartManager_RegisterFile $RestartManagerSession "$INSTDIR\${MAINBINARYNAME}.exe"
      ${If} $0 = 0
        IntOp $3 ${RM_MAX_PROCESSES} * ${RM_PROCESS_INFO_SIZE}
        System::Alloc $3
        Pop $3
        StrCpy $2 ${RM_MAX_PROCESSES}
        System::Call 'RSTRTMGR::RmGetList(i $RestartManagerSession, *i .r1, *i r2r2, p r3, *i .r4) i .r0'
        ${If} $0 = 0
          StrCpy $RunningApps $2
          ${If} $CloseApps = 1
          ${AndIf} $2 > 0
            IntOp $5 $2 - 1
            ${For} $6 0 $5
              IntOp $7 $6 * ${RM_PROCESS_INFO_SIZE}
              IntOp $7 $7 + $3
              System::Call '*$7(i .r8)'
              nsExec::Exec '"$SYSDIR\taskkill.exe" /PID $8'
              Pop $8
            ${Next}
          ${EndIf}
        ${EndIf}
        System::Free $3
      ${EndIf}
      !insertmacro RestartManager_EndSession $RestartManagerSession
    ${EndIf}
  FunctionEnd

  Function OneClickInit
    ${If} $PassiveMode <> 1
    ${AndIf} $UpdateMode <> 1
      StrCpy $OneClick 1
      StrCpy $CloseApps 0
      Call CheckRunningApps
      ${If} $RunningApps > 0
        ; Preguntar antes de cerrarla, por si está exportando.
        nsis_tauri_utils::StrReplace "$(appRunningOkKill)" "{{product_name}}" "${PRODUCTNAME}"
        Pop $AppRunningPrompt
        ${If} ${Cmd} `MessageBox MB_OKCANCEL|MB_ICONINFORMATION $AppRunningPrompt IDCANCEL`
          Quit
        ${EndIf}
        StrCpy $CloseApps 1
        Call CheckRunningApps
        StrCpy $CloseApps 0
        ; Hasta 5 segundos. Si no se cierra, la instalación la fuerza mostrando ya el progreso.
        ${For} $9 1 20
          Call CheckRunningApps
          ${IfThen} $RunningApps = 0 ${|} ${Break} ${|}
          Sleep 250
        ${Next}
      ${EndIf}
      ; A partir de aquí, las mismas pantallas que en modo pasivo: solo el progreso.
      StrCpy $PassiveMode 1
    ${EndIf}
  FunctionEnd
!macroend

!macro NSIS_HOOK_PREINSTALL
  ; Modelos de la versión 1.2 y anteriores, que ya no se usan (89 MB).
  Delete "$INSTDIR\resources\models\detr_panoptic.onnx"
  Delete "$INSTDIR\resources\models\mobilesam_encoder.onnx"
  Delete "$INSTDIR\resources\models\mobilesam_decoder.onnx"
  ${If} $OneClick = 1
    ${If} $LANGUAGE = ${LANG_SPANISH}
      !insertmacro MUI_HEADER_TEXT "Instalando ${PRODUCTNAME} ${VERSION}" "Tarda alrededor de un minuto. La aplicación se abrirá sola al terminar."
    ${Else}
      !insertmacro MUI_HEADER_TEXT "Installing ${PRODUCTNAME} ${VERSION}" "This takes about a minute. The app will open when it is ready."
    ${EndIf}
  ${EndIf}
!macroend

!macro NSIS_HOOK_POSTINSTALL
  ${If} $OneClick = 1
    Call RunMainBinary
  ${EndIf}
!macroend
