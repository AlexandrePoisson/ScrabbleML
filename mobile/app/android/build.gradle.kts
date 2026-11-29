allprojects {
    repositories {
        google()
        mavenCentral()
    }
}

val newBuildDir: Directory =
    rootProject.layout.buildDirectory
        .dir("../../build")
        .get()
rootProject.layout.buildDirectory.value(newBuildDir)

subprojects {
    val newSubprojectBuildDir: Directory = newBuildDir.dir(project.name)
    project.layout.buildDirectory.value(newSubprojectBuildDir)
}
subprojects {
    project.evaluationDependsOn(":app")
}

// camera_android_camerax compiles against CameraX's camera-core API, whose
// classes mention androidx.concurrent.futures.CallbackToFutureAdapter
// without exporting it: javac then fails with "class file for
// androidx.concurrent.futures.CallbackToFutureAdapter not found". Put it on
// the compile classpath of the plugin libraries (compileOnly: the app gets
// it at run time through CameraX anyway).
subprojects {
    plugins.withId("com.android.library") {
        dependencies {
            add("compileOnly", "androidx.concurrent:concurrent-futures:1.2.0")
        }
    }
}

tasks.register<Delete>("clean") {
    delete(rootProject.layout.buildDirectory)
}
