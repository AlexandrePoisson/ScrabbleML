import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Properties

plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

// --- What this build was made from, shown in the app's settings ---
/** Output of a git command, empty if it fails (sources without git). */
fun git(vararg args: String): String = try {
    providers.exec {
        workingDir = rootDir
        commandLine(listOf("git") + args)
        isIgnoreExitValue = true
    }.standardOutput.asText.get().trim()
} catch (e: Exception) {
    ""
}

/** For example "main · commit ca7f37c (modifié)": modified when the build has uncommitted changes. */
fun buildSource(): String {
    val commit = git("rev-parse", "--short", "HEAD")
    if (commit.isEmpty()) return "source inconnue"
    val branch = git("branch", "--show-current").ifEmpty { "sans branche" }
    val modified = if (git("status", "--porcelain", "--untracked-files=no").isEmpty()) "" else " (modifié)"
    return "$branch · commit $commit$modified"
}

android {
    namespace = "com.scrabbleml.scrabbleml"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // TODO: Specify your own unique Application ID (https://developer.android.com/studio/build/application-id.html).
        applicationId = "com.scrabbleml.scrabbleml"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        minSdk = flutter.minSdkVersion
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
        // Read by MainActivity.
        manifestPlaceholders["buildSource"] = buildSource()
        manifestPlaceholders["buildDate"] =
            LocalDateTime.now().format(DateTimeFormatter.ofPattern("dd/MM/yyyy 'à' HH:mm"))
        // Only the ABIs the Rust libraries are built for (the ONNX Runtime
        // AAR also ships x86 and x86_64). Not with `flutter build apk
        // --split-per-abi`: Gradle refuses ndk abiFilters next to ABI splits
        // (the split APKs already hold one ABI each; install the arm64 one).
        if (!project.hasProperty("split-per-abi")) {
            ndk {
                abiFilters += listOf("arm64-v8a", "armeabi-v7a")
            }
        }
    }

    buildTypes {
        release {
            // TODO: Add your own signing config for the release build.
            // Signing with the debug keys for now, so `flutter run --release` works.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}

dependencies {
    // ONNX Runtime for the board OCR (libscrabble_ocr.so opens it at run time).
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")
}

// --- Rust move engine (mobile/rust/scrabble_core) and OCR (scrabble_ocr) ---
// Builds libscrabble_core.so and libscrabble_ocr.so for the phone's CPU with cargo-ndk before every
// Android build, into src/main/jniLibs (packaged automatically in the APK).
// Needs: Rust, `rustup target add aarch64-linux-android armv7-linux-androideabi`,
// `cargo install cargo-ndk`, and the NDK version above (SDK Manager).
// Skip it with `-PskipRust=true` if you built the library by hand.
val jniLibsDir = file("src/main/jniLibs")

fun registerCargoNdk(name: String, crate: String) = tasks.register(name, Exec::class) {
    group = "build"
    description = "Build $crate for Android with cargo-ndk"
    onlyIf { !project.hasProperty("skipRust") }
    workingDir = file("../../../rust/$crate")
    val home = System.getProperty("user.home")
    val cargo = listOf("$home/.cargo/bin/cargo", "$home/.cargo/bin/cargo.exe")
        .map { file(it) }
        .firstOrNull { it.exists() }
        ?.absolutePath ?: "cargo"
    commandLine(
        cargo, "ndk",
        "-t", "arm64-v8a",
        "-t", "armeabi-v7a",
        "-P", "24",
        "-o", jniLibsDir.absolutePath,
        "build", "--release",
    )
    doFirst {
        environment("ANDROID_NDK_HOME", findNdk().absolutePath)
    }
}

val buildRustLib = registerCargoNdk("buildRustLib", "scrabble_core")
val buildOcrLib = registerCargoNdk("buildOcrLib", "scrabble_ocr")

/** NDK used by cargo-ndk: $ANDROID_NDK_HOME, else <sdk>/ndk/<ndkVersion>. */
fun findNdk(): File {
    System.getenv("ANDROID_NDK_HOME")?.let { if (file(it).exists()) return file(it) }
    val props = Properties()
    val localProps = rootProject.file("local.properties")
    if (localProps.exists()) {
        localProps.inputStream().use { stream -> props.load(stream) }
    }
    val sdk = props.getProperty("sdk.dir") ?: System.getenv("ANDROID_HOME") ?: System.getenv("ANDROID_SDK_ROOT")
        ?: throw GradleException("Android SDK not found: set sdk.dir in android/local.properties or ANDROID_HOME")
    val ndk = file("$sdk/ndk/${flutter.ndkVersion}")
    if (!ndk.exists()) {
        throw GradleException(
            "Android NDK ${flutter.ndkVersion} not found in ${ndk.path}. Install it from " +
                "Android Studio > SDK Manager > SDK Tools > NDK (Side by side), or set ANDROID_NDK_HOME."
        )
    }
    return ndk
}

tasks.named("preBuild") { dependsOn(buildRustLib, buildOcrLib) }
