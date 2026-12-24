# ScrabbleML : l'appli (Flutter + Rust)

La page d'accueil mène à la partie (plateau photographié ou saisi, chevalet, meilleurs coups trouvés par le moteur Rust
`../rust/scrabble_core`), au dictionnaire, aux photos d'entraînement et aux réglages : dictionnaire, bonus de 50 points,
nombre de coups proposés, photo automatique, thème. Dans les réglages, « Mesurer la vitesse » lance les
34 positions de référence (`assets/best_moves.json`) et affiche le temps moyen et le temps maximum mesurés sur le
téléphone. Tout fonctionne hors ligne : le dictionnaire ODS8 (449 Ko) est inclus dans l'appli.

## Prérequis (une seule fois)

1. **Flutter 3.50 ou plus récent** : vérifiez avec `flutter doctor`, qui doit afficher Android toolchain OK.
2. **Android NDK 28.2.13676358** : dans Android Studio, ouvrez *Settings > Languages & Frameworks > Android SDK >
   SDK Tools*, cochez *Show Package Details*, puis sous *NDK (Side by side)* cochez `28.2.13676358` et cliquez sur *Apply*.
3. **Rust** (https://rustup.rs), avec ensuite :
   ```bash
   rustup target add aarch64-linux-android armv7-linux-androideabi
   cargo install cargo-ndk
   ```

## Lancer sur le téléphone (USB)

```bash
git clone https://github.com/AlexandrePoisson/ScrabbleML.git
cd ScrabbleML/mobile/app
flutter devices          # l'A40 doit apparaître (SM-A405...)
flutter run              # mode debug : logs + hot reload (r / R), q pour quitter
```

Au premier build, Gradle compile d'abord le moteur Rust pour arm64 et armv7 avec cargo-ndk, ce qui prend
1 à 2 minutes. La bibliothèque est placée dans `android/app/src/main/jniLibs/`, puis Gradle construit l'APK.

Le moteur Rust est toujours compilé en mode release, donc les temps affichés sont valables même avec `flutter run`.
Pour que l'interface soit fluide comme dans la version finale : `flutter run --release` (dans ce mode, le hot reload n'est pas disponible).

## Fabriquer un APK à installer

```bash
flutter build apk --release
adb install -r build/app/outputs/flutter-apk/app-release.apk
```

## Savoir quelle version est installée

Dans l'appli : *Réglages > À propos > Version installée*. On y voit la branche, le commit et la date de compilation ;
« (modifié) » signale des changements non commités. Gradle les inscrit à chaque build (`android/app/build.gradle.kts`),
sans option à ajouter. Pour comparer avec le dépôt : `git log --oneline -1`.

## Problèmes fréquents

* **`Android NDK 28.2.13676358 not found`** : installez cette version (étape 2 des prérequis), ou faites pointer
  `ANDROID_NDK_HOME` vers un NDK déjà installé.
* **`cargo` introuvable** : Gradle cherche `~/.cargo/bin/cargo` puis `cargo` dans le PATH. Relancez le terminal
  ou Android Studio après avoir installé Rust.
* **`Failed to load dynamic library 'libscrabble_core.so'`** : la bibliothèque n'a pas été copiée dans l'APK.
  Vérifiez que `android/app/src/main/jniLibs/arm64-v8a/libscrabble_core.so` existe. Pour la reconstruire à la main :
  ```bash
  cd ../rust/scrabble_core
  cargo ndk -t arm64-v8a -t armeabi-v7a -P 24 -o ../../app/android/app/src/main/jniLibs build --release
  ```

## Tests (sur ordinateur)

```bash
(cd ../rust/scrabble_core && cargo build --release)
SCRABBLE_CORE_LIB=$PWD/../rust/scrabble_core/target/release/libscrabble_core.so flutter test
```

Sous macOS, la bibliothèque s'appelle `libscrabble_core.dylib`. Sous Windows, elle s'appelle `scrabble_core.dll`.

## Fichiers

* `lib/engine.dart` : liaison `dart:ffi` vers l'interface C du moteur (`../rust/scrabble_core/src/ffi.rs`).
* `lib/rack_camera_page.dart` : lecture du chevalet avec la caméra (bouton à droite du champ).
* `lib/home_page.dart` : page d'accueil. `lib/main.dart` : démarrage et page de jeu (plateau, chevalet, résultats).
* `lib/settings.dart` et `lib/settings_page.dart` : réglages, gardés dans `settings.json` sur le téléphone.
* `lib/theme.dart` : couleurs, tuiles et pastilles d'icônes communes aux pages.
* `tool/icon/` : dessins SVG de l'icône de l'appli. Après une modification, `python tool/icon/make_icons.py` refait les
  images Android et iOS.
* `assets/` : dictionnaires `*.dawg`, modèle `cnn_ocr.onnx` + `.json` et `best_moves.json`. C'est l'unique exemplaire de ces fichiers : les scripts Python les régénèrent directement ici, et les tests Rust et Python les lisent ici.
* iOS : le projet est créé, mais la liaison avec la bibliothèque statique Rust n'est pas encore faite (prévu à l'étape 4).
