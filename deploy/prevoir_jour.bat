@echo off
setlocal EnableExtensions
rem ===========================================================================
rem  MyWafacash - Prevision maille JOUR (Classe 2 : produits 7, 28, 33)
rem  Wrapper de PRODUCTION pour scripts\prevoir_jour.py. Etape C3.
rem ===========================================================================
rem
rem  CE QUE CE WRAPPER FAIT, ET RIEN D'AUTRE
rem  ---------------------------------------
rem  Il resout un interpreteur, charge une configuration, REFUSE une
rem  configuration douteuse, appelle le script, journalise et rend le code de
rem  retour. Il ne contient aucune logique metier : ni date, ni flux par
rem  defaut, ni regle. Tout ce qui decide d'une prevision vit en Python.
rem
rem  IL N'Y A AUCUN FLUX PAR DEFAUT, ET C'EST VOLONTAIRE
rem  ---------------------------------------------------
rem  `flux_batch()` retombe sur le flux de DEMONSTRATION quand
rem  MYWAFACASH_BATCH_FLUX est absente. Une tache planifiee qui heriterait de
rem  ce defaut lirait le watermark de la demo, declarerait clôturee une journee
rem  sans rapport et servirait des previsions plausibles sur la mauvaise date,
rem  sans qu'aucune erreur ne le signale. Ce wrapper REFUSE donc de demarrer
rem  sans flux explicite, et refuse le flux de demo meme fourni explicitement :
rem  une demonstration se lance a la main, jamais par une tache de production.
rem
rem  IL N'UTILISE JAMAIS --forcer
rem  ----------------------------
rem  Un historique trop court (R6 : mm56 exige 56 jours connus) doit ressortir
rem  en code 1 et etre VU. `--forcer` persisterait des lignes de refus avec
rem  prediction NULL : c'est une trace, jamais un deblocage, et cela n'a rien a
rem  faire dans une execution automatique.
rem
rem  OU SONT LES VALEURS DE PRODUCTION
rem  ---------------------------------
rem  Jamais ici. Elles vivent dans un fichier NON VERSIONNE, `deploy\.env`
rem  (modele : deploy\.env.exemple), deja couvert par la regle `.env` du
rem  .gitignore. MYWAFACASH_ENV_FILE permet d'en designer un autre.
rem
rem  Usage :  deploy\prevoir_jour.bat  [arguments supplementaires]
rem ===========================================================================

set "RACINE=%~dp0.."
set "DEBUT=%TIME%"

rem --- 1. Configuration : fichier .env, puis environnement du processus ------
rem L'environnement DEJA POSE a la priorite : le fichier ne remplit que les
rem trous. Sinon, une valeur passee volontairement par l'exploitant pour un
rem rejeu serait silencieusement ecrasee par le fichier.
if not defined MYWAFACASH_ENV_FILE set "MYWAFACASH_ENV_FILE=%~dp0.env"
if exist "%MYWAFACASH_ENV_FILE%" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%MYWAFACASH_ENV_FILE%") do (
        if not defined %%A set "%%A=%%B"
    )
)

rem --- 2. Journal : un fichier par JOUR, dans un dossier hors depot ----------
if not defined MYWAFACASH_LOG_DIR set "MYWAFACASH_LOG_DIR=%RACINE%\logs"
if not exist "%MYWAFACASH_LOG_DIR%" mkdir "%MYWAFACASH_LOG_DIR%" 2>nul

rem --- 3. Interpreteur : le venv du projet, sauf indication contraire --------
rem Resolu AVANT la date, parce qu'il sert aussi a la calculer.
if not defined MYWAFACASH_PYTHON set "MYWAFACASH_PYTHON=%RACINE%\venv\Scripts\python.exe"
if not exist "%MYWAFACASH_PYTHON%" (
    rem Un `where python` de secours prendrait l'interpreteur du PATH, donc
    rem potentiellement un autre environnement, sans les dependances du projet.
    rem Mieux vaut un refus lisible qu'une execution dans le mauvais venv.
    call :ECHEC 2 "interpreteur introuvable : %MYWAFACASH_PYTHON% (poser MYWAFACASH_PYTHON si le venv est ailleurs)"
    exit /b 2
)

rem `%DATE%` depend des parametres regionaux : le meme .bat produirait
rem `prevoir_jour_28/07/2026.log` sur un poste et un nom valide sur un autre.
rem L'interpreteur deja resolu donne une date ISO sur toutes les machines.
set "JOUR="
rem `for /f` avec un chemin d'interpreteur entre guillemets impose un
rem echappement fragile, dependant du chemin d'installation. Passer par un
rem fichier temporaire coute une ligne et se comporte partout de la meme facon.
set "MARQUE_JOUR=%TEMP%\mywafacash_prevoir_jour_%RANDOM%.tmp"
call "%MYWAFACASH_PYTHON%" -c "import datetime;print(datetime.date.today().isoformat())" > "%MARQUE_JOUR%" 2>nul
if exist "%MARQUE_JOUR%" set /p JOUR=<"%MARQUE_JOUR%"
if exist "%MARQUE_JOUR%" del "%MARQUE_JOUR%" 2>nul
if not defined JOUR (
    call :ECHEC 2 "l'interpreteur %MYWAFACASH_PYTHON% n'a pas repondu ; environnement Python inutilisable"
    exit /b 2
)
set "JOURNAL=%MYWAFACASH_LOG_DIR%\prevoir_jour_%JOUR%.log"

call :TRACE "=========================================================="
call :TRACE "MyWafacash - prevision maille JOUR - demarrage %DATE% %DEBUT%"
call :TRACE "racine      : %RACINE%"
call :TRACE "interpreteur: %MYWAFACASH_PYTHON%"
call :TRACE "config      : %MYWAFACASH_ENV_FILE%"

rem --- 4. Garde-fous de configuration (code 2, avant tout appel) -------------
if not defined MYWAFACASH_BATCH_FLUX (
    call :ECHEC 2 "MYWAFACASH_BATCH_FLUX n'est pas definie. Aucun flux par defaut n'est applique : sans flux, la clôture des journees retomberait sur le flux de demonstration. Renseigner deploy\.env."
    exit /b 2
)
if "%MYWAFACASH_BATCH_FLUX%"=="" (
    call :ECHEC 2 "MYWAFACASH_BATCH_FLUX est vide."
    exit /b 2
)
if /I "%MYWAFACASH_BATCH_FLUX%"=="demo_p8_6a" (
    call :ECHEC 2 "MYWAFACASH_BATCH_FLUX vaut le flux de DEMONSTRATION 'demo_p8_6a'. Une tache de production ne tourne jamais sur la demo ; corriger deploy\.env."
    exit /b 2
)

rem L'architecture decide de la TABLE d'etat lue (batch_agregation_etat ou
rem batch_temps_reel_etat). Posee a une autre valeur, elle ferait chercher le
rem watermark dans une table que le worker n'alimente pas : watermark absent,
rem refus, et cause indevinable. On la pose, ou on refuse l'incoherence -- on
rem ne l'ecrase jamais en silence.
if not defined MYWAFACASH_BATCH_ARCHITECTURE set "MYWAFACASH_BATCH_ARCHITECTURE=temps_reel"
if /I not "%MYWAFACASH_BATCH_ARCHITECTURE%"=="temps_reel" (
    call :ECHEC 2 "MYWAFACASH_BATCH_ARCHITECTURE vaut '%MYWAFACASH_BATCH_ARCHITECTURE%' ; ce wrapper sert l'architecture 'temps_reel'. Lancer le script a la main si l'intention est autre."
    exit /b 2
)

call :TRACE "flux        : %MYWAFACASH_BATCH_FLUX%"
call :TRACE "architecture: %MYWAFACASH_BATCH_ARCHITECTURE%"
call :TRACE "serveur SQL : %MYWAFACASH_SQL_SERVER% / %MYWAFACASH_SQL_DATABASE%"
call :TRACE "----------------------------------------------------------"

rem --- 5. Appel. LECTURE + ECRITURE des previsions, jamais --forcer ----------
rem `--ecrire` persiste dans monitoring_predictions par MERGE idempotent : deux
rem executions le meme jour produisent la meme ligne. C'est la raison pour
rem laquelle une relance manuelle apres incident est sans danger.
pushd "%RACINE%"
rem `call` : sans lui, un interpreteur qui serait un .cmd (shim conda, py.bat)
rem prendrait la main sans jamais rendre le controle -- ni code de retour, ni
rem journal de fin. Sur un .exe, `call` est sans effet.
call "%MYWAFACASH_PYTHON%" "scripts\prevoir_jour.py" --flux "%MYWAFACASH_BATCH_FLUX%" --ecrire %* >> "%JOURNAL%" 2>&1
set "CODE=%ERRORLEVEL%"
popd

rem --- 6. Traduction du code de retour --------------------------------------
if "%CODE%"=="0" (
    call :TRACE "RESULTAT 0 : previsions produites et persistees."
) else if "%CODE%"=="1" (
    rem R6 tombe ici. Aucune ecriture n'a eu lieu : le script annule en bloc
    rem des qu'un produit n'est pas 'ok'. Ce n'est PAS une panne technique.
    call :TRACE "RESULTAT 1 : refus METIER. Au moins un produit n'est pas 'ok' (typiquement mm56 / produit 28, historique insuffisant). AUCUNE prevision n'a ete ecrite, et aucune n'est forcee. Voir le detail ci-dessus."
) else if "%CODE%"=="2" (
    call :TRACE "RESULTAT 2 : erreur de CONFIGURATION (flux, architecture, connexion). Rien n'a ete lu ni ecrit."
) else (
    call :TRACE "RESULTAT %CODE% : erreur INATTENDUE (exception non rattrapee, SQL injoignable, interpreteur). Consulter la trace ci-dessus."
)
call :TRACE "fin %DATE% %TIME% - code %CODE%"
call :TRACE ""

rem Le code du script est rendu TEL QUEL au Planificateur de taches, qui
rem l'affiche en "Dernier resultat d'execution". L'ecraser par 0 rendrait tout
rem echec invisible depuis la console de supervision.
endlocal & exit /b %CODE%

rem ===========================================================================
:TRACE
rem Ecrit a la fois a l'ecran (lancement manuel) et dans le journal (tache).
echo %~1
if defined JOURNAL echo %~1>> "%JOURNAL%"
exit /b 0

:ECHEC
rem %1 = code, %2 = message. Le journal peut ne pas exister encore : `:TRACE`
rem le gere, et le message reste visible a l'ecran dans tous les cas.
echo ERREUR [%~1] %~2 1>&2
if defined JOURNAL echo ERREUR [%~1] %~2>> "%JOURNAL%"
exit /b 0
