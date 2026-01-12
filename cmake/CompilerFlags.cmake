message(STATUS ">> Choix de compilateur demande : ${CMAKE_CXX_COMPILER}")

set(CONFIG_COMPILER "none" CACHE STRING "Choix de la configuration du compilateur : not_optimized / medium / fast / aggressive / none")
message(STATUS ">> Choix de la configuration du compilateur demande : ${CONFIG_COMPILER}")

set(FLAG_CONFIG_COMPILER "none" CACHE STRING "Flag possible pour le choix de la compilation")
message(STATUS ">> Choix des flags pour la compilation : ${CONFIG_COMPILER_FLAG}")

if(NOT (FLAG_CONFIG_COMPILER STREQUAL "none"))
    set(COMPILER_CLANG_FLAG_PREFIX "")
    set(CMAKE_CXX_FLAGS "")
    set(CMAKE_C_FLAGS "")
    set(CMAKE_CXX_FLAGS_DEBUG "")
    set(CMAKE_C_FLAGS_DEBUG "")
endif()

# -------------------------------------------------------------------
# WINDOWS
# -------------------------------------------------------------------
if(WIN32)
    set(COMPILER_CLANG_FLAG_PREFIX "/clang:")

    set(CMAKE_CXX_FLAGS_RELEASE "/DWIN32 /D_WINDOWS")
    message(STATUS ">> Environnement detecte : Windows")

    # Toujours utile côte Windows
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
    add_compile_options($<$<CONFIG:Release>:/DNDEBUG>)

    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
        add_compile_definitions(USE_CLANG)
        add_link_options(-fuse-ld=lld)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        # --- INTEL ICX ---
        add_compile_definitions(USE_ICX)
        message(STATUS ">> Utilisation du compilateur Intel ICX")

        # Définitions générales
        add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)

        add_compile_options(
            $<$<CONFIG:Debug>:/Zi> # Génère les symboles de débogage (PDB)
            #$<$<CONFIG:Debug>:/Gh> # Instrumente l’entrée/sortie des fonctions (profil/trace)
        )

        if(FLAG_CONFIG_COMPILER STREQUAL "ipgo-gen")
            # Génère les infos de profilage (préparation IPGO)
            set(TARGET_COMPILER_FLAGS "-fprofile-generate=app-%e.profraw")
        elseif(FLAG_CONFIG_COMPILER STREQUAL "ipgo-use")
            # Utilisation des informations apres la campagne d'execution IPGO
            set(TARGET_COMPILER_FLAGS "-fprofile-use=app.prof")
        endif()

        if(FLAG_CONFIG_COMPILER STREQUAL "vtune-profiling")
            add_compile_definitions(VTUNE_PROFILING)
            add_compile_options(/Zi)
        endif()

        if(FLAG_CONFIG_COMPILER STREQUAL "hwpgo-gen")
            # Génère les infos de profilage (préparation PGO/VTune)
            add_compile_options(-fprofile-sample-generate)
            add_link_options(-fprofile-sample-generate)
        elseif(FLAG_CONFIG_COMPILER STREQUAL "hwpgo-use")
            # Utilisation des informations apres la campagne d'execution PGO
            add_compile_options(
                -fprofile-sample-use=${CMAKE_BINARY_DIR}/pgo/final.profdata
                -mllvm -unpredictable-hints-file=${CMAKE_BINARY_DIR}/pgo/app.misp.prof
            )
        endif()

        if(CONFIG_COMPILER STREQUAL "not_optimized")
            message(STATUS ">> Mode compilation : NOT OPTIMIZED")
            add_compile_options(
                /O1
                /fp:precise # Math précises (respect strict IEEE, résultats reproductibles)
                /EHsc # Exceptions standard C++ (catch des exceptions synchrones uniquement)
                /QxHost # Pour permettre d'executer des commandes avx
            )
        elseif(CONFIG_COMPILER STREQUAL "medium")
            message(STATUS ">> Mode compilation : MEDIUM OPTIMIZATION")
            add_compile_options(
                /O2 # Niveau d’optimisation élevé (équilibre perfs/temps de compile)
                /fp:fast # Math rapides (peut assouplir les garanties IEEE)
                /QxHost # Génère du code optimisé pour le CPU hôte (SSE/AVX/AVX2/AVX-512 si dispo)
                /Qansi-alias # Alias strict pour permettre des vectos/hoisting plus agressifs
                /Qopt-prefetch:2 # Logiciel de prefetch niveau 2 (modéré)
                /Qopt-report:1 # Rapport d’optimisation concis (où/quoi a été optimisé)
            )
        elseif(CONFIG_COMPILER STREQUAL "fast")
            message(STATUS ">> Mode compilation : FAST OPTIMIZATION")
            add_compile_options(
                /O3 # Optimisation maximale (agressive sur le pipeline)
                /Qipo # IPO / Link-Time Optimization inter-procédurale
                /QxHost # Génère du code optimisé pour le CPU hôte (SSE/AVX/AVX2/AVX-512 si dispo)
                /fp:fast # Math rapides (peut assouplir les garanties IEEE)
                /Qunroll:2 # Déroulage automatique des boucles (facteur/heuristique ~2)
                /Qansi-alias # Alias strict pour permettre des vectos/hoisting plus agressifs
                /Qopt-zmm-usage:high # Favorise l’usage des registres ZMM (AVX-512) si disponibles
                /Qopt-prefetch:3 # Prefetch agressif (niveau élevé)
                /Qvec # Active la vectorisation automatique des boucles
                /Qopt-report:1 # Rapport d’optimisation concis (où/quoi a été optimisé)
            )
        elseif(CONFIG_COMPILER STREQUAL "aggressive")
            message(STATUS ">> Mode compilation : AGGRESSIVE OPTIMIZATION (ICX)")
            add_compile_options(
                /O3
                /fp:fast # use more aggressive optimizations when implementing floating-point calculations. May affect the accuracy or reproducibility of floating-point computations
                /Qipo # Enables interprocedural optimization between files
                /Qvec # Enables loop vectorization
                /QxHost # generate instructions for the highest instruction set available on the compilation host processor
                /Qunroll:3
                /Qopt-prefetch:3 # Prefetch agressif [0:5]
                /Qopt-zmm-usage:high # Favorise l’usage des registres ZMM (AVX-512) si disponibles
                /GR- # disables C++ Runtime Type Information (RTTI)
                /EHs- /EHa- # Disables synchronous/asynchronous C++ exception
                /EHc # Tells the compiler to assume that extern "C" functions do not throw exceptions
                /Qopt-report:3 # create a report with medium details, plus all other details
                /Qopt-report-phase:all # All optimizer phases
            )
        elseif(CONFIG_COMPILER STREQUAL "none")
            add_compile_options(/QxHost) # Pour permettre d'executer des commandes avx
        else()
            message(WARNING "CONFIG_COMPILER non reconnu (valeurs valides : not_optimized, medium, fast, aggressive)")
        endif()

        # SIMD / ARCHI
        if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
            add_compile_definitions(USE_AVX2) # Active le code spécifique AVX2 côté source
            # AVX-512 auto-activé via -xHost si disponible
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        # MSVC natif
        add_compile_definitions(USE_MSVC)
        message(STATUS ">> Utilisation de MSVC")

        # --- Définitions générales ---
        add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
        add_compile_options(
            /Zc:preprocessor # Utilise le préprocesseur conforme C++17 (nouveau comportement)
            /Zc:__cplusplus # Définit correctement la macro __cplusplus selon la norme
            /permissive- # Force un comportement strictement conforme à la norme C++
            /bigobj # Autorise de très gros fichiers objets
            /MP # Compilation parallèle des fichiers sources
        )
        add_compile_options(/W4) # Niveau d’avertissements élevé

        add_compile_options(
            $<$<CONFIG:Debug>:/Zi> # Génère les symboles de débogage (PDB)
            $<$<CONFIG:Debug>:/Gh> # Instrumente les entrées/sorties de fonctions pour le profilage
        )

        # --- Configurations d’optimisation ---
        if(CONFIG_COMPILER STREQUAL "not_optimized")
            message(STATUS ">> Mode compilation : NOT OPTIMIZED (MSVC)")
            add_compile_options(
                /Od # Aucune optimisation
                /Zi # Informations de debug
                /RTC1 # Vérifications à l'exécution (overflow, init, etc.)
                /fp:precise # Mathématiques exactes (conformes IEEE)
                /EHsc # Exceptions standard C++ (synchrones uniquement)
            )

        elseif(CONFIG_COMPILER STREQUAL "medium")
            message(STATUS ">> Mode compilation : MEDIUM OPTIMIZATION (MSVC)")
            add_compile_options(
                /O2 # Optimisation pour la vitesse
                /fp:fast # Math rapides (permet fusion, réassociations)
                /GL # Whole Program Optimization (Link-time opti)
                /Gy # Fonctions séparées (facilite l’inlining)
                /Gw # Données séparées
                /Ob2 # Inline agressif
            )

        elseif(CONFIG_COMPILER STREQUAL "fast")
            message(STATUS ">> Mode compilation : FAST OPTIMIZATION (MSVC)")
            add_compile_options(
                /O2 # Optimisation pour la vitesse
                /GL # Whole Program Optimization
                /fp:fast # Math rapides (permet fusion, réassociations)
                /Ot # Favorise la vitesse sur la taille
                /Ob3 # Inlining agressif
                /Qpar # Active l’auto-parallélisation des boucles
                /Oi # Inline des fonctions intrinsèques
                /GF # Met les chaînes constantes dans une section partagée
                /Gy /Gw # Sépare fonctions et données pour un meilleur contrôle des optis
                /GS- # Supprime les vérifications de sécurité de pile
            )
        elseif(CONFIG_COMPILER STREQUAL "aggressive")
            message(STATUS ">> Mode compilation : AGGRESSIVE OPTIMIZATION (MSVC)")
            add_compile_options(
                /O2 # Optimise pour la vitesse maximale
                /Ox # Active toutes les optimisations de haut niveau
                /Ot # Favorise la vitesse plutôt que la taille du binaire
                /Ob3 # Inlining agressif
                /Oi # Inline des fonctions intrinsèques
                /GL # Whole Program Optimization
                /fp:fast # Math rapides (IEEE non garanti)
                /fp:except- # Ignore exceptions IEEE
                /Gy /Gw # Sépare fonctions et données pour un meilleur contrôle des optis
                /GS- # Supprime les vérifications de sécurité de pile
                /GR- # Désactive la RTTI (typeid/dynamic_cast indisponibles)
                /EHa- # Désactive la gestion des exceptions (C++ et SEH)
                /Qvec-report:2 # Rapport de vectorisation
            )
            add_link_options(
                /LTCG # LTO côté link (obligatoire avec /GL)
                /OPT:REF # Supprime les fonctions et données non utilisées (dead code elimination)
                /OPT:ICF # Fusionne les fonctions ou objets identiques (Identical COMDAT Folding)
            )
        elseif(CONFIG_COMPILER STREQUAL "none")
        
        else()
            message(WARNING "CONFIG_COMPILER non reconnu (valeurs valides : not_optimized, medium, fast, aggressive)")
        endif()

        if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
            add_compile_options(/arch:AVX2) # Active les instructions AVX2 sur les plateformes 64 bits
            add_compile_definitions(USE_AVX2)
        endif()

        # Windows ARM64 : NEON (implicite)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
            add_compile_definitions(USE_NEON)
        endif()

    else()
        message(FATAL_ERROR "Compilateur non supporte sur Windows : ${CMAKE_CXX_COMPILER}")
    endif()
# -------------------------------------------------------------------
# UNIX (Linux / macOS)
# -------------------------------------------------------------------
elseif(UNIX)
    message(STATUS ">> Environnement detecte : Linux / macOS")
    add_compile_options($<$<CONFIG:Debug>:/DNDEBUG>)

    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_compile_definitions(USE_CLANG)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -lstdc++")

        add_compile_definitions(USE_ICX)
        message(STATUS ">> Utilisation du compilateur Intel ICX")

        add_compile_options(
            $<$<CONFIG:Debug>:-g> # Génère les symboles de débogage
        )

        if(CONFIG_COMPILER STREQUAL "not_optimized")
            message(STATUS ">> Mode compilation : NOT OPTIMIZED (ICX)")
            add_compile_options(-O0 -g -fp-model -mavx2 -mavx precise -fno-inline)

        elseif(CONFIG_COMPILER STREQUAL "medium")
            message(STATUS ">> Mode compilation : MEDIUM OPTIMIZATION (ICX)")
            add_compile_options(
                -O2
                -fp-model fast=1
                -xHost
                -qopt-prefetch=2
                -qopt-report=1
            )

        elseif(CONFIG_COMPILER STREQUAL "fast")
            message(STATUS ">> Mode compilation : FAST OPTIMIZATION (ICX)")
            add_compile_options(
                -O3
                -xHost
                -ipo
                -unroll-aggressive
                -fp-model fast=2
                -qopt-zmm-usage=high
                -fno-math-errno
                -fstrict-aliasing
                -fomit-frame-pointer
                -qopt-prefetch=3
                -qopt-streaming-stores=always
                -qopt-report=2
                -qopt-report-phase=vec
                -ansi-alias
            )

        elseif(CONFIG_COMPILER STREQUAL "aggressive")
            message(STATUS ">> Mode compilation : AGGRESSIVE OPTIMIZATION (ICX)")
            add_compile_options(
                -ffast-math
                -O3
                -ipo
                -xHost
                -fp-model fast=2
                -ansi-alias
                -qopt-zmm-usage=high
                -qopt-prefetch=4
                -qopt-streaming-stores=always
                -qopt-mem-layout-trans=3
                -funroll-loops
                -fno-exceptions
                -fno-rtti
                -fomit-frame-pointer
                -fstrict-aliasing
                -qopt-report=3
                -qopt-report-phase=vec
            )
        elseif(CONFIG_COMPILER STREQUAL "none")
        
        else()
            message(WARNING "CONFIG_COMPILER non reconnu (valeurs valides : not_optimized, medium, fast, aggressive)")
        endif()

        if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
            add_compile_definitions(USE_AVX2)
        endif()

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
            add_compile_definitions(USE_NEON)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        add_compile_definitions(USE_GCC)
        message(STATUS ">> Utilisation du compilateur GCC")

        add_compile_options(
            $<$<CONFIG:Debug>:-g>
            $<$<CONFIG:Debug>:-pg>
        )

        if(CONFIG_COMPILER STREQUAL "not_optimized")
            message(STATUS ">> Mode compilation : NOT OPTIMIZED (GCC)")
            add_compile_options(
                -O0 # Aucune optimisation 
                -fno-inline # Pas d'inline de fonctions
            )

        elseif(CONFIG_COMPILER STREQUAL "medium")
            message(STATUS ">> Mode compilation : MEDIUM OPTIMIZATION (GCC)")
            add_compile_options(
                -O2 # Optimisation rapide
                -march=native # Cible l’architecture CPU locale (exploite SSE/AVX disponibles)
                -ffast-math # Math rapides (fusion, réassociation, désactivation sécurité IEEE)
                -fno-omit-frame-pointer # Supprime le pointeur de pile (moins de debug, plus rapide)
            )

        elseif(CONFIG_COMPILER STREQUAL "fast")
            message(STATUS ">> Mode compilation : FAST OPTIMIZATION (GCC)")
            add_compile_options(
                -O3 # Optimisation maximale
                -march=native # Cible l’architecture CPU locale (exploite SSE/AVX disponibles)
                -funroll-loops # Déroulage automatique des boucles
                -ffast-math # Math rapides (fusion, réassociation, désactivation sécurité IEEE)
                -fno-math-errno # Ignore la mise à jour d’errno dans les fonctions math (gain perf)
                -fstrict-aliasing # Suppose aliasing strict (optimisation plus agressive)
                -fomit-frame-pointer # Supprime le pointeur de pile (moins de debug, plus rapide)
            )

        elseif(CONFIG_COMPILER STREQUAL "aggressive")
            message(STATUS ">> Mode compilation : AGGRESSIVE OPTIMIZATION (GCC)")
            add_compile_options(
                -Ofast # Combine -O3 + optimisations non sûres IEEE pour la vitesse
                -march=native # Cible l’architecture CPU locale (exploite SSE/AVX disponibles)
                -mtune=native # Ajuste la planification pour le CPU local (améliore pipeline)
                -funroll-loops # Déroulage automatique des boucles
                -fstrict-aliasing # Suppose aliasing strict (optimisation plus agressive)
                -fomit-frame-pointer # Supprime le pointeur de pile (moins de debug, plus rapide)
                -fno-math-errno # Ignore la mise à jour d’errno dans les fonctions math (gain perf)
                -fno-exceptions # Supprime la gestion des exceptions C++
                -fno-trapping-math # Ignore exceptions de calcul (ex. overflow, NaN)
                -freciprocal-math # Remplace divisions par multiplications réciproques (approximation)
            )
        elseif(CONFIG_COMPILER STREQUAL "none")
        
        else()
            message(WARNING "CONFIG_COMPILER non reconnu (valeurs valides : not_optimized, medium, fast, aggressive)")
        endif()

        # SIMD (x86_64)
        if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
            add_compile_definitions(USE_AVX2)
            add_compile_options(-mfma -mavx2)
        endif()

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
            add_compile_definitions(USE_NEON)
        endif()
    else()
        message(FATAL_ERROR "Compilateur non supporte sur cette plateforme : ${COMPILER}")
    endif()
else()
    message(FATAL_ERROR "Systeme d'exploitation non pris en charge")
endif()

if(NOT (CONFIG_COMPILER STREQUAL "not_optimized"))
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON) # Opitmisation durant le linkage
endif()

# -------------------------------------------------------------------
# Flags de compilations
# -------------------------------------------------------------------

# --- LLVM ---
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(STATUS ">> Utilisation de Clang-cl (LLVM pour Windows)")

    add_compile_options(
        $<$<CONFIG:Debug>:${COMPILER_CLANG_FLAG_PREFIX}-g> # Génère les symboles de débogage (DWARF/PDB)
        $<$<CONFIG:Debug>:${COMPILER_CLANG_FLAG_PREFIX}-pg> # Active le profilage gprof (instrumentation)
    )

    if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        # Pour l'acces a _Float16
        add_compile_options(${COMPILER_CLANG_FLAG_PREFIX}-mf16c)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
        # Pour eviter une erreur lie a l'utilisation d'un Nan avec la compilation de Google Benchmark
        add_compile_options(${COMPILER_CLANG_FLAG_PREFIX}-Wno-nan-infinity-disabled)
    endif()

    # Choix du niveau d’optimisation
    if(CONFIG_COMPILER STREQUAL "not_optimized")
        message(STATUS ">> Mode compilation : NOT OPTIMIZED")
        add_compile_options(
            # Pas d'optimisation, symboles debug
            ${COMPILER_CLANG_FLAG_PREFIX}-O0 # Pas d’optimisation
        )
    elseif(CONFIG_COMPILER STREQUAL "medium")
        message(STATUS ">> Mode compilation : MEDIUM OPTIMIZATION")
        # Ajout de quelques optimisations LLVM
        add_compile_options(
            ${COMPILER_CLANG_FLAG_PREFIX}-O2 # Optimisation équilibrée
            ${COMPILER_CLANG_FLAG_PREFIX}-march=native # Cible l’architecture CPU locale (exploite SSE/AVX disponibles)
        )
    elseif(CONFIG_COMPILER STREQUAL "fast")
        message(STATUS ">> Mode compilation : FAST OPTIMIZATION")
        add_compile_options(
            ${COMPILER_CLANG_FLAG_PREFIX}-O3 # Optimisation maximale (pipeline d’optimisations complet)
            ${COMPILER_CLANG_FLAG_PREFIX}-march=native # Cible l’architecture CPU locale (exploite SSE/AVX disponibles)
            ${COMPILER_CLANG_FLAG_PREFIX}-funroll-loops # Déroulage automatique des boucles
            ${COMPILER_CLANG_FLAG_PREFIX}-ffast-math # Math rapides (fusion, réassociation, désactivation sécurité IEEE)
            ${COMPILER_CLANG_FLAG_PREFIX}-fno-math-errno # Ignore la mise à jour d’errno dans les fonctions math (gain perf)
            ${COMPILER_CLANG_FLAG_PREFIX}-fstrict-aliasing # Suppose aliasing strict (optimisation plus agressive)
            ${COMPILER_CLANG_FLAG_PREFIX}-fomit-frame-pointer # Supprime le pointeur de pile (moins de debug, plus rapide)
        )
    elseif(CONFIG_COMPILER STREQUAL "aggressive")
        message(STATUS ">> Mode compilation : AGGRESSIVE OPTIMIZATION")
        add_compile_options(
            ${COMPILER_CLANG_FLAG_PREFIX}-Ofast # Combine -O3 + optimisations non sûres IEEE pour la vitesse
            ${COMPILER_CLANG_FLAG_PREFIX}-O3 # Optimisation maximale
            ${COMPILER_CLANG_FLAG_PREFIX}-flto
            ${COMPILER_CLANG_FLAG_PREFIX}-march=native # Cible l’architecture CPU locale (exploite SSE/AVX disponibles)
            ${COMPILER_CLANG_FLAG_PREFIX}-mtune=native # Ajuste la planification pour le CPU local (améliore pipeline)
            ${COMPILER_CLANG_FLAG_PREFIX}-funroll-loops # Déroulage automatique des boucles
            ${COMPILER_CLANG_FLAG_PREFIX}-ffast-math # Math rapides (fusion, réassociation, désactivation sécurité IEEE)
            ${COMPILER_CLANG_FLAG_PREFIX}-fassociative-math # Autorise la réassociation des opérations (a + b) + c = a + (b + c)
            ${COMPILER_CLANG_FLAG_PREFIX}-freciprocal-math # Remplace divisions par multiplications réciproques (approximation)
            ${COMPILER_CLANG_FLAG_PREFIX}-fno-trapping-math # Ignore exceptions de calcul (ex. overflow, NaN)
            ${COMPILER_CLANG_FLAG_PREFIX}-fstrict-aliasing # Suppose aliasing strict (optimisation plus agressive)
            ${COMPILER_CLANG_FLAG_PREFIX}-fomit-frame-pointer # Supprime le pointeur de pile (moins de debug, plus rapide)
            ${COMPILER_CLANG_FLAG_PREFIX}-fno-exceptions # Supprime la gestion des exceptions C++
            ${COMPILER_CLANG_FLAG_PREFIX}-fno-rtti # Désactive la RTTI (typeid, dynamic_cast)
            ${COMPILER_CLANG_FLAG_PREFIX}-fno-math-errno # Ignore la mise à jour d’errno dans les fonctions math (gain perf)
            ${COMPILER_CLANG_FLAG_PREFIX}-fvectorize # Active la vectorisation automatique des boucles
            ${COMPILER_CLANG_FLAG_PREFIX}-fslp-vectorize # Active la vectorisation horizontale (SLP) intra-bloc
            #${COMPILER_CLANG_FLAG_PREFIX}-Rpass=loop-vectorize # Affiche les boucles vectorisées
            #${COMPILER_CLANG_FLAG_PREFIX}-Rpass-missed=loop-vectorize # Affiche les boucles non vectorisées et la raison
            ${COMPILER_CLANG_FLAG_PREFIX}-Rpass=.*
            ${COMPILER_CLANG_FLAG_PREFIX}-Rpass-missed=.*
            ${COMPILER_CLANG_FLAG_PREFIX}-Rpass-analysis=.*
            ${COMPILER_CLANG_FLAG_PREFIX}-fsave-optimization-record
        )
    elseif(CONFIG_COMPILER STREQUAL "none")
        
    else()
        message(WARNING "CONFIG_COMPILER non reconnu (valeurs valides : not_optimized, medium, fast, aggressive)")
    endif()

    # SIMD x86_64 (AVX2 + FMA en Release/RelWithDebInfo)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
        add_compile_options(${COMPILER_CLANG_FLAG_PREFIX}-mfma) # Active les instructions FMA (fused multiply-add) si dispo
        add_compile_definitions(USE_AVX2)
    endif()

    # Windows ARM64 : NEON (implicite), on tag juste une define
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
        add_compile_definitions(USE_NEON)
    endif()
endif()