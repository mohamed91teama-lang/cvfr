package com.mteama.laserguide

import android.Manifest
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.TextureView
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.mteama.laserguide.databinding.ActivityMainBinding
import com.mteama.laserguide.databinding.DialogPasswordBinding
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var settings: LaserSettings
    private lateinit var processor: LaserProcessor
    private var otgCamera: OtgCameraManager? = null

    private var settingsVisible = false
    private var settingsUnlocked = false
    private var toneGen: ToneGenerator? = null
    private val processing = AtomicBoolean(false)
    private var ignoreSpinnerSelect = false
    private var lastCamStatus = "Waiting for permissions..."
    private var otgSurfaceTexture: SurfaceTexture? = null

    private val sliderLabels = mutableListOf<Pair<TextView, String>>()

    companion object {
        private const val REQ_CAMERA = 1001
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Keep screen ALWAYS ON (prevent phone from sleeping / locking)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        if (!OpenCVLoader.initDebug()) {
            Toast.makeText(this, "OpenCV failed to initialize", Toast.LENGTH_LONG).show()
        }

        settings = LaserSettings.load(this)
        processor = LaserProcessor(settings)
        toneGen = try {
            ToneGenerator(AudioManager.STREAM_NOTIFICATION, 100)
        } catch (_: Exception) {
            null
        }

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.tvOtgSurface.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                otgSurfaceTexture = surface
                tryStartCameraIfPermitted()
            }
            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {}
            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                otgSurfaceTexture = null
                return true
            }
            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {}
        }

        applyOrientation(settings.orientation)
        setupControls()
        retranslate()
        showNoCamera("no_cam", lastCamStatus)

        if (hasCameraPermission()) {
            tryStartCameraIfPermitted()
        } else {
            lastCamStatus = "Requesting CAMERA permission..."
            showNoCamera("no_cam", lastCamStatus)
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.CAMERA),
                REQ_CAMERA
            )
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (intent.action == UsbManager.ACTION_USB_DEVICE_ATTACHED) {
            val device = getUsbDevice(intent)
            if (device != null && hasCameraPermission()) {
                otgCamera?.onUsbAttachedIntent(device) ?: startOtgCamera()
            }
        }
    }

    @Suppress("DEPRECATION")
    private fun getUsbDevice(intent: Intent): UsbDevice? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
        } else {
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
        }
    }

    private fun hasCameraPermission(): Boolean {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
    }

    private fun tryStartCameraIfPermitted() {
        if (hasCameraPermission() && otgSurfaceTexture != null) {
            startOtgCamera()
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CAMERA) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                tryStartCameraIfPermitted()
            } else {
                lastCamStatus = "CAMERA permission denied"
                showNoCamera("no_cam", lastCamStatus)
                Toast.makeText(
                    this,
                    "لازم توافق على صلاحية الكاميرا لتشغيل كاميرا OTG",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    private fun startOtgCamera() {
        if (otgCamera != null) {
            otgCamera?.refresh()
            return
        }
        lastCamStatus = "Searching for OTG camera..."
        showNoCamera("no_cam", lastCamStatus)

        otgCamera = OtgCameraManager(
            context = this,
            surfaceTextureProvider = { otgSurfaceTexture ?: binding.tvOtgSurface.surfaceTexture },
            onDevicesChanged = { devices ->
                runOnUiThread { populateCameraSpinner(devices.size) }
            },
            onFrameBgr = { bgr ->
                if (processing.compareAndSet(false, true)) {
                    try {
                        handleFrame(bgr)
                    } finally {
                        processing.set(false)
                    }
                }
            },
            onDisconnected = {
                runOnUiThread { showNoCamera("cam_disconnected", lastCamStatus) }
            },
            onStatus = { status ->
                lastCamStatus = status
                runOnUiThread {
                    val noDevs = otgCamera?.connectedDevices.isNullOrEmpty()
                    if (noDevs || status.contains("error", true) || status.contains("denied", true) || status.contains("cancelled", true)) {
                        showNoCamera("no_cam", status)
                    }
                    binding.tvInfo.text = "${t("waiting_cam")}\n$status"
                }
            }
        )
        otgCamera?.start()
    }

    override fun onResume() {
        super.onResume()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    override fun onDestroy() {
        otgCamera?.release()
        toneGen?.release()
        super.onDestroy()
    }

    private fun applyOrientation(mode: String) {
        val isPortrait = mode == "portrait"
        requestedOrientation = if (isPortrait) {
            ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        } else {
            ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
        }
        if (isPortrait) {
            binding.rootLayout.orientation = LinearLayout.VERTICAL
            binding.canvasContainer.layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1.0f
            )
            binding.sidePanel.layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1.15f
            ).apply {
                topMargin = dpToPx(8)
                marginStart = 0
            }
        } else {
            binding.rootLayout.orientation = LinearLayout.HORIZONTAL
            binding.canvasContainer.layoutParams = LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.MATCH_PARENT, 1.0f
            )
            binding.sidePanel.layoutParams = LinearLayout.LayoutParams(
                dpToPx(300), LinearLayout.LayoutParams.MATCH_PARENT
            ).apply {
                topMargin = 0
                marginStart = dpToPx(8)
            }
        }
    }

    private fun dpToPx(dp: Int): Int {
        return (dp * resources.displayMetrics.density).roundToInt()
    }

    private fun t(key: String) = Translations.t(settings.lang, key)

    private fun setupControls() {
        binding.btnSettings.setOnClickListener { toggleSettings() }

        binding.chkEnlarge.isChecked = settings.enlargeCircle
        binding.chkEnlarge.setOnCheckedChangeListener { _, checked ->
            settings.enlargeCircle = checked
        }

        binding.btnSaveSettings.setOnClickListener {
            val ok = settings.save(this)
            if (ok) {
                binding.btnSaveSettings.text = t("settings_saved")
                binding.btnSaveSettings.setTextColor(ContextCompat.getColor(this, R.color.status_ok))
            } else {
                binding.btnSaveSettings.text = t("settings_save_fail")
                binding.btnSaveSettings.setTextColor(ContextCompat.getColor(this, R.color.status_err))
            }
            binding.btnSaveSettings.postDelayed({
                binding.btnSaveSettings.text = t("save_settings")
                binding.btnSaveSettings.setTextColor(ContextCompat.getColor(this, R.color.accent))
            }, 1500)
        }

        if (settings.lang == "ar") binding.rbAr.isChecked = true else binding.rbEn.isChecked = true
        binding.rgLang.setOnCheckedChangeListener { _, checkedId ->
            settings.lang = if (checkedId == R.id.rbAr) "ar" else "en"
            retranslate()
        }

        if (settings.orientation == "portrait") binding.rbPortrait.isChecked = true else binding.rbLandscape.isChecked = true
        binding.rgOrientation.setOnCheckedChangeListener { _, checkedId ->
            val newOrient = if (checkedId == R.id.rbPortrait) "portrait" else "landscape"
            if (newOrient != settings.orientation) {
                settings.orientation = newOrient
                settings.save(this)
                applyOrientation(newOrient)
            }
        }

        binding.btnRefreshOtg.setOnClickListener {
            if (!hasCameraPermission()) {
                ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
            } else {
                startOtgCamera()
            }
        }

        binding.spCamera.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, pos: Int, id: Long) {
                if (ignoreSpinnerSelect) {
                    ignoreSpinnerSelect = false
                    return
                }
                val cam = otgCamera ?: return
                if (cam.connectedDevices.isNotEmpty()) {
                    settings.cameraIdx = pos
                    cam.selectDevice(pos)
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        // Frame Size (X x Y) — exact match to main1.py (320..1600)
        binding.etFrameW.setText(settings.frameW.toString())
        binding.etFrameH.setText(settings.frameH.toString())
        binding.btnApplySize.setOnClickListener { applyFrameSize() }

        // White Tuning (exact match to main1.py)
        addIntSlider(binding.containerWhite, "white_v", settings.whiteMin, 100, 255) { settings.whiteMin = it }
        addIntSlider(binding.containerWhite, "white_s", settings.whiteSMax, 0, 180) { settings.whiteSMax = it }

        // Optional Red Border / Halo Tuning (exact match to main1.py)
        binding.chkRedBorder.isChecked = settings.useRedBorder
        binding.chkRedBorder.setOnCheckedChangeListener { _, checked ->
            settings.useRedBorder = checked
        }
        addIntSlider(binding.containerRed, "red_s", settings.redSMin, 30, 255) { settings.redSMin = it }
        addIntSlider(binding.containerRed, "red_v", settings.redVMin, 20, 255) { settings.redVMin = it }

        // Small Dot Filtering (exact match to main1.py: min_area 1..2000)
        addIntSlider(binding.containerFilter, "min_area", settings.minArea, 1, 2000) { settings.minArea = it }
        addFloatSlider(binding.containerFilter, "roundness", settings.aspectMin, 0.0, 1.0, 0.05) { settings.aspectMin = it }

        binding.chkFilterShape.isChecked = settings.filterShape
        binding.chkFilterShape.setOnCheckedChangeListener { _, checked ->
            settings.filterShape = checked
        }

        // Centering
        rebuildCenterSliders()

        binding.btnResetCenter.setOnClickListener {
            settings.centerX = settings.frameW / 2
            settings.centerY = settings.frameH / 2
            rebuildCenterSliders()
        }

        binding.btnCalibrate.setOnClickListener {
            if (otgCamera?.connectedDevices.isNullOrEmpty()) {
                binding.btnCalibrate.text = t("calib_no_cam")
                binding.btnCalibrate.setTextColor(ContextCompat.getColor(this, R.color.status_err))
                binding.btnCalibrate.postDelayed({ restoreCalibBtn() }, 1800)
                return@setOnClickListener
            }
            processor.startCalibration()
            binding.btnCalibrate.text = t("calibrating")
            binding.btnCalibrate.setTextColor(ContextCompat.getColor(this, R.color.status_warn))
        }
    }

    private fun applyFrameSize() {
        val fw = binding.etFrameW.text.toString().trim().toIntOrNull()
        val fh = binding.etFrameH.text.toString().trim().toIntOrNull()
        if (fw == null || fh == null || fw !in 320..1600 || fh !in 320..1600) {
            binding.btnApplySize.text = t("size_invalid")
            binding.btnApplySize.setTextColor(ContextCompat.getColor(this, R.color.status_err))
            binding.btnApplySize.postDelayed({ restoreApplySizeBtn() }, 1500)
            return
        }

        settings.frameW = fw
        settings.frameH = fh
        binding.etFrameW.setText(fw.toString())
        binding.etFrameH.setText(fh.toString())

        val maxRoi = minOf(fw, fh) / 2
        settings.centerX = settings.centerX.coerceIn(0, fw)
        settings.centerY = settings.centerY.coerceIn(0, fh)
        settings.roiRadius = settings.roiRadius.coerceIn(30, maxRoi)
        rebuildCenterSliders()

        binding.btnApplySize.text = "${t("size_applied")} ($fw×$fh)"
        binding.btnApplySize.setTextColor(ContextCompat.getColor(this, R.color.status_ok))
        binding.btnApplySize.postDelayed({ restoreApplySizeBtn() }, 1500)
    }

    private fun restoreApplySizeBtn() {
        binding.btnApplySize.text = t("apply_size")
        binding.btnApplySize.setTextColor(ContextCompat.getColor(this, R.color.accent))
    }

    private fun rebuildCenterSliders() {
        binding.containerCentering.removeAllViews()
        sliderLabels.removeAll { it.second in listOf("center_x", "center_y", "roi_radius", "deadband") }
        val maxRoi = (minOf(settings.frameW, settings.frameH) / 2).coerceAtLeast(30)
        addIntSlider(binding.containerCentering, "center_x", settings.centerX.coerceIn(0, settings.frameW), 0, settings.frameW) { settings.centerX = it }
        addIntSlider(binding.containerCentering, "center_y", settings.centerY.coerceIn(0, settings.frameH), 0, settings.frameH) { settings.centerY = it }
        addIntSlider(binding.containerCentering, "roi_radius", settings.roiRadius.coerceIn(30, maxRoi), 30, maxRoi) { settings.roiRadius = it }
        addIntSlider(binding.containerCentering, "deadband", settings.centerTol, 0, 100) { settings.centerTol = it }
    }

    private fun addIntSlider(
        parent: LinearLayout,
        key: String,
        initial: Int,
        minVal: Int,
        maxVal: Int,
        onChange: (Int) -> Unit
    ) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dpToPx(3), 0, dpToPx(3))
        }
        val lbl = TextView(this).apply {
            text = t(key)
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_dim))
            textSize = 10f
            layoutParams = LinearLayout.LayoutParams(dpToPx(86), LinearLayout.LayoutParams.WRAP_CONTENT)
        }
        sliderLabels.add(lbl to key)

        val edit = EditText(this).apply {
            setText(initial.toString())
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.accent))
            setBackgroundResource(R.drawable.bg_input)
            textSize = 10f
            gravity = Gravity.CENTER
            inputType = InputType.TYPE_CLASS_NUMBER
            imeOptions = EditorInfo.IME_ACTION_DONE
            setPadding(dpToPx(2), dpToPx(3), dpToPx(2), dpToPx(3))
            layoutParams = LinearLayout.LayoutParams(dpToPx(48), LinearLayout.LayoutParams.WRAP_CONTENT)
        }

        val sb = SeekBar(this).apply {
            max = (maxVal - minVal).coerceAtLeast(1)
            progress = (initial - minVal).coerceIn(0, max)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) {
                    val v = p + minVal
                    if (fromUser) {
                        edit.setText(v.toString())
                        onChange(v)
                    }
                }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) {}
            })
        }

        fun applyEdit() {
            val parsed = edit.text.toString().toIntOrNull()
            if (parsed != null) {
                val clamped = parsed.coerceIn(minVal, maxVal)
                edit.setText(clamped.toString())
                sb.progress = clamped - minVal
                onChange(clamped)
            } else {
                edit.setText((sb.progress + minVal).toString())
            }
        }

        edit.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_DONE) {
                applyEdit()
                edit.clearFocus()
                true
            } else {
                false
            }
        }
        edit.setOnFocusChangeListener { _, hasFocus ->
            if (!hasFocus) applyEdit()
        }

        row.addView(lbl)
        row.addView(sb)
        row.addView(edit)
        parent.addView(row)
    }

    private fun addFloatSlider(
        parent: LinearLayout,
        key: String,
        initial: Double,
        minVal: Double,
        maxVal: Double,
        step: Double,
        onChange: (Double) -> Unit
    ) {
        val steps = ((maxVal - minVal) / step).roundToInt().coerceAtLeast(1)
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dpToPx(3), 0, dpToPx(3))
        }
        val lbl = TextView(this).apply {
            text = t(key)
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_dim))
            textSize = 10f
            layoutParams = LinearLayout.LayoutParams(dpToPx(86), LinearLayout.LayoutParams.WRAP_CONTENT)
        }
        sliderLabels.add(lbl to key)

        val edit = EditText(this).apply {
            setText("%.2f".format(initial))
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.accent))
            setBackgroundResource(R.drawable.bg_input)
            textSize = 10f
            gravity = Gravity.CENTER
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            imeOptions = EditorInfo.IME_ACTION_DONE
            setPadding(dpToPx(2), dpToPx(3), dpToPx(2), dpToPx(3))
            layoutParams = LinearLayout.LayoutParams(dpToPx(48), LinearLayout.LayoutParams.WRAP_CONTENT)
        }

        val sb = SeekBar(this).apply {
            max = steps
            progress = ((initial - minVal) / step).roundToInt().coerceIn(0, steps)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) {
                    val v = minVal + p * step
                    if (fromUser) {
                        edit.setText("%.2f".format(v))
                        onChange(v)
                    }
                }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) {}
            })
        }

        fun applyEdit() {
            val parsed = edit.text.toString().toDoubleOrNull()
            if (parsed != null) {
                val clamped = parsed.coerceIn(minVal, maxVal)
                val rounded = ((clamped / step).roundToInt() * step).coerceIn(minVal, maxVal)
                edit.setText("%.2f".format(rounded))
                sb.progress = ((rounded - minVal) / step).roundToInt().coerceIn(0, steps)
                onChange(rounded)
            } else {
                edit.setText("%.2f".format(minVal + sb.progress * step))
            }
        }

        edit.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_DONE) {
                applyEdit()
                edit.clearFocus()
                true
            } else {
                false
            }
        }
        edit.setOnFocusChangeListener { _, hasFocus ->
            if (!hasFocus) applyEdit()
        }

        row.addView(lbl)
        row.addView(sb)
        row.addView(edit)
        parent.addView(row)
    }

    private fun populateCameraSpinner(count: Int) {
        val items = if (count > 0) {
            (0 until count).map { "OTG Camera $it" }
        } else {
            listOf("OTG Camera 0 (Waiting...)")
        }
        ignoreSpinnerSelect = true
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        binding.spCamera.adapter = adapter
    }

    private fun retranslate() {
        title = t("title")
        binding.lblHeader.text = t("header")
        binding.chkEnlarge.text = t("enlarge_circle")
        binding.lblModeSection.text = t("mode_section")
        binding.btnSaveSettings.text = t("save_settings")
        binding.lblLangSection.text = t("language")
        binding.lblOrientationSection.text = t("orientation")
        binding.rbLandscape.text = t("orient_landscape")
        binding.rbPortrait.text = t("orient_portrait")
        binding.lblCamSection.text = t("camera")
        binding.btnRefreshOtg.text = t("refresh_otg")
        binding.lblMaskSection.text = t("mask_preview")
        binding.lblFrameSize.text = t("frame_size_section")
        binding.lblFrameW.text = t("frame_w_lbl")
        binding.lblFrameH.text = t("frame_h_lbl")
        binding.btnApplySize.text = t("apply_size")
        binding.lblWhiteSection.text = t("white_sub_section")
        binding.lblRedSection.text = t("red_section")
        binding.chkRedBorder.text = t("red_border_chk")
        binding.lblFilterSection.text = t("filter_section")
        binding.chkFilterShape.text = t("filter_check")
        binding.lblCentering.text = t("centering")
        binding.btnResetCenter.text = t("reset_center")
        binding.lblCalibSection.text = t("calibration_section")
        binding.btnCalibrate.text = t("calibrate_btn")
        binding.lblLive.text = t("live_data")
        binding.lblCredit.text = t("credit")
        binding.lblPhone.text = t("phone")

        for ((tv, key) in sliderLabels) {
            tv.text = t(key)
        }

        if (settingsVisible) {
            binding.btnSettings.text = t("settings_close")
            binding.btnSettings.setTextColor(ContextCompat.getColor(this, R.color.accent))
        } else {
            binding.btnSettings.text = t("settings_btn")
            binding.btnSettings.setTextColor(ContextCompat.getColor(this, R.color.text_dim))
        }
    }

    private fun toggleSettings() {
        if (settingsVisible) {
            binding.settingsPanel.visibility = View.GONE
            binding.lblLive.visibility = View.VISIBLE
            binding.tvInfo.visibility = View.VISIBLE
            settingsVisible = false
            binding.btnSettings.text = t("settings_btn")
            binding.btnSettings.setTextColor(ContextCompat.getColor(this, R.color.text_dim))
            return
        }
        if (!settingsUnlocked) {
            askPassword {
                settingsUnlocked = true
                showSettings()
            }
            return
        }
        showSettings()
    }

    private fun showSettings() {
        binding.settingsPanel.visibility = View.VISIBLE
        binding.lblLive.visibility = View.GONE
        binding.tvInfo.visibility = View.GONE
        settingsVisible = true
        binding.btnSettings.text = t("settings_close")
        binding.btnSettings.setTextColor(ContextCompat.getColor(this, R.color.accent))
    }

    private fun askPassword(onUnlocked: () -> Unit) {
        val db = DialogPasswordBinding.inflate(layoutInflater)
        db.tvPwdTitle.text = t("pwd_title")
        db.tvPwdPrompt.text = t("pwd_prompt")
        db.btnPwdOpen.text = t("pwd_open")
        db.btnPwdCancel.text = t("pwd_cancel")

        val dlg = AlertDialog.Builder(this)
            .setView(db.root)
            .create()

        db.btnPwdOpen.setOnClickListener {
            val entered = db.etPwd.text.toString()
            if (SerialSystem.sha256Hex(entered) == LaserSettings.SETTINGS_PASSWORD_HASH) {
                dlg.dismiss()
                onUnlocked()
            } else {
                db.tvPwdError.text = t("pwd_wrong")
                db.etPwd.setText("")
            }
        }
        db.btnPwdCancel.setOnClickListener { dlg.dismiss() }
        dlg.show()
    }

    private fun restoreCalibBtn() {
        binding.btnCalibrate.text = t("calibrate_btn")
        binding.btnCalibrate.setTextColor(ContextCompat.getColor(this, R.color.accent))
    }

    private fun handleFrame(rawBgr: Mat) {
        val out = processor.process(rawBgr)

        if (out.justCentered) {
            toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 120)
        }

        val rgba = Mat()
        Imgproc.cvtColor(out.frameBgr, rgba, Imgproc.COLOR_BGR2RGBA)
        val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        rgba.release()
        out.frameBgr.release()

        val maskRgba = Mat()
        if (out.previewMask.channels() == 3) {
            Imgproc.cvtColor(out.previewMask, maskRgba, Imgproc.COLOR_BGR2RGBA)
        } else {
            Imgproc.cvtColor(out.previewMask, maskRgba, Imgproc.COLOR_GRAY2RGBA)
        }
        val maskBmp = Bitmap.createBitmap(maskRgba.cols(), maskRgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(maskRgba, maskBmp)
        maskRgba.release()
        out.previewMask.release()

        runOnUiThread {
            binding.ivCanvas.setImageBitmap(bmp)
            binding.ivMask.setImageBitmap(maskBmp)
            binding.tvInfo.text = out.infoText

            out.calibFinished?.let { (ax, ay) ->
                rebuildCenterSliders()
                binding.btnCalibrate.text = "${t("calibrated")}  ($ax, $ay)"
                binding.btnCalibrate.setTextColor(ContextCompat.getColor(this, R.color.status_ok))
                binding.btnCalibrate.postDelayed({ restoreCalibBtn() }, 2200)
            }
            if (out.calibFailedNoBeam) {
                binding.btnCalibrate.text = t("calib_no_beam")
                binding.btnCalibrate.setTextColor(ContextCompat.getColor(this, R.color.status_err))
                binding.btnCalibrate.postDelayed({ restoreCalibBtn() }, 1800)
            }
        }
    }

    private fun showNoCamera(key: String, detail: String = "") {
        val W = settings.frameW.coerceIn(320, 1600)
        val H = settings.frameH.coerceIn(320, 1600)
        val frame = Mat.zeros(H, W, CvType.CV_8UC3)
        val msg = Translations.t("en", key)
        Imgproc.putText(
            frame, msg, Point((W / 2 - 170).coerceAtLeast(10).toDouble(), (H / 2).toDouble()),
            Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, Scalar(60.0, 60.0, 220.0), 2, Imgproc.LINE_AA
        )
        if (detail.isNotEmpty()) {
            Imgproc.putText(
                frame, detail, Point((W / 2 - 220).coerceAtLeast(10).toDouble(), (H / 2 + 45).toDouble()),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0.0, 217.0, 255.0), 1, Imgproc.LINE_AA
            )
        }
        val rgba = Mat()
        Imgproc.cvtColor(frame, rgba, Imgproc.COLOR_BGR2RGBA)
        val bmp = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        frame.release()
        rgba.release()
        binding.ivCanvas.setImageBitmap(bmp)
        binding.tvInfo.text = if (detail.isNotEmpty()) "${t("waiting_cam")}\n$detail" else t("waiting_cam")
    }
}
