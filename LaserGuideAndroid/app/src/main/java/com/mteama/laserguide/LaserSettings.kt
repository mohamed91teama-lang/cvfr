package com.mteama.laserguide

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * Exact 1:1 settings model matching main1.py (Laser Centering — White Only).
 */
data class LaserSettings(
    var frameW: Int = DEFAULT_W,
    var frameH: Int = DEFAULT_H,
    var minArea: Int = 150,
    var aspectMin: Double = 0.45,
    var filterShape: Boolean = true,
    var roiRadius: Int = 330,
    var centerTol: Int = 5,
    var centerX: Int = DEFAULT_W / 2,
    var centerY: Int = DEFAULT_H / 2,
    var whiteMin: Int = 200,
    var whiteSMax: Int = 60,
    var useRedBorder: Boolean = false,
    var redSMin: Int = 120,
    var redVMin: Int = 80,
    var enlargeCircle: Boolean = false,
    var lang: String = "en",
    var cameraIdx: Int = 0,
    var orientation: String = "landscape"
) {
    companion object {
        const val DEFAULT_W = 720
        const val DEFAULT_H = 720
        const val W = 720
        const val H = 720
        // SHA-256("1265") — exact match to main1.py
        const val SETTINGS_PASSWORD_HASH =
            "23b0cc711cca646227414df7e7acb15e878b93723280f388f33f24b5dab92b0b"

        private const val FILE_NAME = "laser_settings.json"

        fun load(context: Context): LaserSettings {
            val s = LaserSettings()
            val file = File(context.filesDir, FILE_NAME)
            if (!file.exists()) return s
            return try {
                val obj = JSONObject(file.readText(Charsets.UTF_8))
                s.minArea = obj.optInt("min_area", s.minArea)
                s.aspectMin = obj.optDouble("aspect_min", s.aspectMin)
                s.filterShape = obj.optBoolean("filter_shape", s.filterShape)
                s.roiRadius = obj.optInt("roi_radius", s.roiRadius)
                s.centerTol = obj.optInt("center_tol", s.centerTol)
                s.centerX = obj.optInt("center_x", s.centerX)
                s.centerY = obj.optInt("center_y", s.centerY)

                val fw = obj.optInt("frame_w", DEFAULT_W)
                val fh = obj.optInt("frame_h", DEFAULT_H)
                if (fw in 320..1600 && fh in 320..1600) {
                    s.frameW = fw
                    s.frameH = fh
                }

                // Keep saved center & ROI within frame bounds (same as main1.py)
                s.centerX = s.centerX.coerceIn(0, s.frameW)
                s.centerY = s.centerY.coerceIn(0, s.frameH)
                val maxRoi = minOf(s.frameW, s.frameH) / 2
                s.roiRadius = s.roiRadius.coerceIn(30, maxRoi)

                s.useRedBorder = obj.optBoolean("use_red_border", s.useRedBorder)
                s.redSMin = obj.optInt("red_s_min", s.redSMin)
                s.redVMin = obj.optInt("red_v_min", s.redVMin)
                s.whiteMin = obj.optInt("white_min", s.whiteMin)
                s.whiteSMax = obj.optInt("white_s_max", s.whiteSMax)
                s.enlargeCircle = obj.optBoolean("enlarge_circle", s.enlargeCircle)

                val lg = obj.optString("lang", "en")
                s.lang = if (lg == "ar" || lg == "en") lg else "en"
                s.cameraIdx = obj.optInt("camera_idx", 0)
                val ori = obj.optString("orientation", "landscape")
                s.orientation = if (ori == "portrait" || ori == "landscape") ori else "landscape"
                s
            } catch (_: Exception) {
                s
            }
        }
    }

    fun save(context: Context): Boolean {
        return try {
            val obj = JSONObject().apply {
                put("min_area", minArea)
                put("aspect_min", aspectMin)
                put("filter_shape", filterShape)
                put("roi_radius", roiRadius)
                put("center_tol", centerTol)
                put("center_x", centerX)
                put("center_y", centerY)
                put("white_min", whiteMin)
                put("frame_w", frameW)
                put("frame_h", frameH)
                put("white_s_max", whiteSMax)
                put("use_red_border", useRedBorder)
                put("red_s_min", redSMin)
                put("red_v_min", redVMin)
                put("enlarge_circle", enlargeCircle)
                put("lang", lang)
                put("camera_idx", cameraIdx)
                put("orientation", orientation)
            }
            File(context.filesDir, FILE_NAME).writeText(obj.toString(2), Charsets.UTF_8)
            true
        } catch (_: Exception) {
            false
        }
    }
}
