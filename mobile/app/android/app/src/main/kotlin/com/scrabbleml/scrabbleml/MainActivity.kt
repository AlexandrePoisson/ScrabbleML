package com.scrabbleml.scrabbleml

import android.content.pm.PackageManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "scrabbleml/build")
            .setMethodCallHandler { call, result ->
                if (call.method == "info") result.success(buildInfo()) else result.notImplemented()
            }
    }

    /** Written in the manifest by app/build.gradle.kts. */
    private fun buildInfo(): Map<String, String> {
        val meta = packageManager.getApplicationInfo(packageName, PackageManager.GET_META_DATA).metaData
        return mapOf(
            "version" to (packageManager.getPackageInfo(packageName, 0).versionName ?: "?"),
            "source" to (meta.getString("buildSource") ?: "?"),
            "date" to (meta.getString("buildDate") ?: "?"),
        )
    }
}
