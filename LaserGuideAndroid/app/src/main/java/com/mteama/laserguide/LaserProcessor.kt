package com.mteama.laserguide

import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.util.ArrayDeque
import kotlin.math.*

/**
 * Exact 1:1 port of main1.py (Laser Centering — White Only):
 * - Center-cropped _fit_frame (no stretching)
 * - White-only detection with medianBlur(5), ellipse OPEN(5x5)x2 & CLOSE(9x9)x2
 * - Convex hull smoothing + distance-transform weighted centroid
 * - Temporal stabilization: deque(maxlen=7) median + EMA (alpha=0.25)
 * - Optional Red Border / Halo (0..15 & 145..180) gated by pointPolygonTest >= 0
 * - Strict 2x zoom centered from (centerX, centerY) with safe .clone()
 * - Preview mask showing single largest smoothed white hull (+ red hull if enabled)
 */
class LaserProcessor(private val settings: LaserSettings) {

    private val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))
    private val closeKernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(9.0, 9.0))

    // Temporal stabilization state (exact match to main1.py)
    private val smoothBuf = ArrayDeque<Triple<Double, Double, Double>>(7)
    private var smoothX: Double? = null
    private var smoothY: Double? = null
    private var smoothR: Double? = null
    private var missFrames = 0
    private var lastZoomFlag = false

    var wasCentered: Boolean = false
        private set

    // Calibration state
    var isCalibrating: Boolean = false
        private set
    private val calibSamples = mutableListOf<Point>()
    private var calibStartMs: Long = 0L
    private val calibDurationMs: Long = 1500L

    data class WhiteBeamResult(
        val wx: Double,
        val wy: Double,
        val hull: MatOfPoint,
        val hullArea: Double
    )

    data class RedBorderResult(
        val rx: Double,
        val ry: Double,
        val hull: MatOfPoint,
        val area: Double
    )

    data class ProcessOutput(
        val frameBgr: Mat,
        val previewMask: Mat, // 1-channel or 3-channel BGR depending on redBorderOn
        val infoText: String,
        val justCentered: Boolean,
        val calibFinished: Pair<Int, Int>? = null,
        val calibFailedNoBeam: Boolean = false
    )

    fun startCalibration() {
        if (isCalibrating) return
        isCalibrating = true
        calibSamples.clear()
        calibStartMs = System.currentTimeMillis()
    }

    /**
     * Center-crop camera frame to match target X:Y aspect ratio (no stretching).
     * Exact port of _fit_frame() in main1.py.
     */
    private fun fitFrame(src: Mat, targetW: Int, targetH: Int): Mat {
        val fh = src.rows()
        val fw = src.cols()
        val targetRatio = targetW.toDouble() / targetH.toDouble()
        val srcRatio = fw.toDouble() / fh.toDouble()
        val cropped: Mat
        if (srcRatio > targetRatio) {
            val newW = (fh * targetRatio).roundToInt().coerceIn(1, fw)
            val x0 = max(0, (fw - newW) / 2)
            cropped = Mat(src, Rect(x0, 0, newW, fh)).clone()
        } else {
            val newH = (fw / targetRatio).roundToInt().coerceIn(1, fh)
            val y0 = max(0, (fh - newH) / 2)
            cropped = Mat(src, Rect(0, y0, fw, newH)).clone()
        }
        return if (cropped.cols() != targetW || cropped.rows() != targetH) {
            val out = Mat()
            Imgproc.resize(cropped, out, Size(targetW.toDouble(), targetH.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            cropped.release()
            out
        } else {
            cropped
        }
    }

    /**
     * Exact port of _mask_white() in main1.py.
     */
    private fun maskWhite(hsv: Mat): Mat {
        val sMax = settings.whiteSMax.toDouble()
        val vMin = settings.whiteMin.toDouble()
        val m = Mat()
        Core.inRange(hsv, Scalar(0.0, 0.0, vMin), Scalar(180.0, sMax, 255.0), m)
        Imgproc.medianBlur(m, m, 5)
        Imgproc.morphologyEx(m, m, Imgproc.MORPH_OPEN, kernel, Point(-1.0, -1.0), 2)
        Imgproc.morphologyEx(m, m, Imgproc.MORPH_CLOSE, closeKernel, Point(-1.0, -1.0), 2)
        return m
    }

    /**
     * Exact port of _mask_red_halo() in main1.py.
     * Covers both red (0..15) and magenta/pink-red (145..180) laser halo.
     */
    private fun maskRedHalo(hsv: Mat): Mat {
        val sMin = settings.redSMin.toDouble()
        val vMin = settings.redVMin.toDouble()
        val m1 = Mat()
        val m2 = Mat()
        Core.inRange(hsv, Scalar(0.0, sMin, vMin), Scalar(15.0, 255.0, 255.0), m1)
        Core.inRange(hsv, Scalar(145.0, sMin, vMin), Scalar(180.0, 255.0, 255.0), m2)
        val m = Mat()
        Core.bitwise_or(m1, m2, m)
        m1.release()
        m2.release()
        Imgproc.GaussianBlur(m, m, Size(5.0, 5.0), 0.0)
        Imgproc.morphologyEx(m, m, Imgproc.MORPH_OPEN, kernel, Point(-1.0, -1.0), 1)
        Imgproc.morphologyEx(m, m, Imgproc.MORPH_CLOSE, kernel, Point(-1.0, -1.0), 2)
        return m
    }

    /**
     * Distance-transform weighted centroid for sub-pixel accuracy.
     */
    private fun weightedCenter(contour: MatOfPoint, maskSize: Size): Point? {
        val rect = Imgproc.boundingRect(contour)
        if (rect.width == 0 || rect.height == 0) return null

        val pad = 2
        val x0 = max(0, rect.x - pad)
        val y0 = max(0, rect.y - pad)
        val x1 = min(maskSize.width.toInt(), rect.x + rect.width + pad)
        val y1 = min(maskSize.height.toInt(), rect.y + rect.height + pad)
        val roiW = x1 - x0
        val roiH = y1 - y0
        if (roiW <= 0 || roiH <= 0) return null

        val roi = Mat.zeros(roiH, roiW, CvType.CV_8UC1)
        val pts = contour.toArray()
        for (p in pts) {
            p.x -= x0
            p.y -= y0
        }
        val shifted = MatOfPoint(*pts)
        Imgproc.drawContours(roi, listOf(shifted), -1, Scalar(255.0), -1)
        shifted.release()

        val dist = Mat()
        Imgproc.distanceTransform(roi, dist, Imgproc.DIST_L2, 5)

        var total = 0.0
        var sumX = 0.0
        var sumY = 0.0
        val roiData = ByteArray(roiW * roiH)
        val distData = FloatArray(roiW * roiH)
        roi.get(0, 0, roiData)
        dist.get(0, 0, distData)
        roi.release()
        dist.release()

        for (y in 0 until roiH) {
            val rowOff = y * roiW
            for (x in 0 until roiW) {
                val idx = rowOff + x
                if ((roiData[idx].toInt() and 0xFF) > 0) {
                    val w = distData[idx].toDouble()
                    total += w
                    sumX += x * w
                    sumY += y * w
                }
            }
        }

        if (total <= 0.0) {
            val M = Imgproc.moments(contour)
            if (M.m00 == 0.0) return null
            return Point(M.m10 / M.m00, M.m01 / M.m00)
        }
        return Point(sumX / total + x0, sumY / total + y0)
    }

    private fun contourToHull(contour: MatOfPoint): MatOfPoint {
        val hullIdx = MatOfInt()
        Imgproc.convexHull(contour, hullIdx)
        val cPts = contour.toArray()
        val idxs = hullIdx.toArray()
        hullIdx.release()
        val hPts = Array(idxs.size) { cPts[idxs[it]] }
        return MatOfPoint(*hPts)
    }

    /**
     * Exact port of _find_white_beam() in main1.py.
     */
    private fun findWhiteBeam(
        maskWhite: Mat,
        zoom: Double
    ): Pair<WhiteBeamResult?, Triple<Int, Int, Int>> {
        val cnts = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(maskWhite, cnts, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
        hierarchy.release()

        if (cnts.isEmpty()) return Pair(null, Triple(0, 0, 0))

        val areaMin = settings.minArea * zoom * zoom
        val aspectMin = settings.aspectMin
        val filt = settings.filterShape
        val nTotal = cnts.size
        var nArea = 0
        var nShape = 0
        var best: MatOfPoint? = null
        var bestArea = 0.0

        for (c in cnts) {
            val a = Imgproc.contourArea(c)
            if (a < areaMin) continue
            nArea++
            if (filt) {
                val r = Imgproc.boundingRect(c)
                if (r.width == 0 || r.height == 0) continue
                val ratio = min(r.width, r.height).toDouble() / max(r.width, r.height).toDouble()
                if (ratio < aspectMin) {
                    nShape++
                    continue
                }
            }
            if (a > bestArea) {
                bestArea = a
                best = c
            }
        }

        if (best == null) return Pair(null, Triple(nTotal, nArea, nShape))

        val hull = contourToHull(best)
        val hullArea = Imgproc.contourArea(hull)

        val center = weightedCenter(hull, maskWhite.size()) ?: run {
            val M = Imgproc.moments(hull)
            if (M.m00 == 0.0) {
                hull.release()
                return Pair(null, Triple(nTotal, nArea, nShape))
            }
            Point(M.m10 / M.m00, M.m01 / M.m00)
        }

        return Pair(
            WhiteBeamResult(center.x, center.y, hull, hullArea),
            Triple(nTotal, nArea, nShape)
        )
    }

    fun process(rawBgr: Mat): ProcessOutput {
        val fw = settings.frameW.coerceIn(320, 1600)
        val fh = settings.frameH.coerceIn(320, 1600)
        var frame = fitFrame(rawBgr, fw, fh)

        val cxOrig = settings.centerX.coerceIn(0, fw)
        val cyOrig = settings.centerY.coerceIn(0, fh)
        val tolOrig = settings.centerTol
        val roiROrig = settings.roiRadius

        // Disable zoom during calibration for full-frame visibility
        val zoomActive = settings.enlargeCircle && !isCalibrating
        val zoomFactor = if (zoomActive) 2.0 else 1.0

        val cx: Int
        val cy: Int
        val roiR: Int
        val tol: Int

        // ---- Step 1: Digital Zoom strictly from the CENTER OF THE CIRCLE ----
        if (zoomActive) {
            val cropW = (fw / zoomFactor).toInt()
            val cropH = (fh / zoomFactor).toInt()
            val halfW = cropW / 2
            val halfH = cropH / 2

            val padLeft = max(0, halfW - cxOrig)
            val padTop = max(0, halfH - cyOrig)
            val padRight = max(0, (cxOrig + halfW) - fw)
            val padBottom = max(0, (cyOrig + halfH) - fh)

            val src = if (padLeft > 0 || padTop > 0 || padRight > 0 || padBottom > 0) {
                val padded = Mat()
                Core.copyMakeBorder(
                    frame, padded,
                    padTop, padBottom, padLeft, padRight,
                    Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0)
                )
                padded
            } else {
                frame
            }

            val x1 = (cxOrig + padLeft) - halfW
            val y1 = (cyOrig + padTop) - halfH
            val cropped = Mat(src, Rect(x1, y1, cropW, cropH)).clone()
            if (src !== frame) src.release()
            Imgproc.resize(cropped, frame, Size(fw.toDouble(), fh.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            cropped.release()

            cx = fw / 2
            cy = fh / 2
            roiR = (roiROrig * zoomFactor).toInt()
            tol = (tolOrig * zoomFactor).toInt()
        } else {
            cx = cxOrig
            cy = cyOrig
            roiR = roiROrig
            tol = tolOrig
        }

        // ---- Step 2: White-only detection ----
        val hsv = Mat()
        Imgproc.cvtColor(frame, hsv, Imgproc.COLOR_BGR2HSV)
        val maskFull = maskWhite(hsv)

        val mask: Mat = if (isCalibrating) {
            maskFull
        } else {
            val roi = Mat.zeros(maskFull.size(), CvType.CV_8UC1)
            Imgproc.circle(roi, Point(cx.toDouble(), cy.toDouble()), roiR, Scalar(255.0), -1)
            val masked = Mat()
            Core.bitwise_and(maskFull, roi, masked)
            roi.release()
            maskFull.release()
            masked
        }

        // ---- Center markers ----
        val roiColor = if (zoomActive) Scalar(255.0, 200.0, 0.0) else Scalar(180.0, 180.0, 60.0)
        val roiThickness = if (zoomActive) 2 else 1
        Imgproc.circle(frame, Point(cx.toDouble(), cy.toDouble()), roiR, roiColor, roiThickness, Imgproc.LINE_AA)
        Imgproc.circle(frame, Point(cx.toDouble(), cy.toDouble()), tol, Scalar(255.0, 255.0, 0.0), 2, Imgproc.LINE_AA)
        Imgproc.drawMarker(frame, Point(cx.toDouble(), cy.toDouble()), Scalar(255.0, 255.0, 0.0), Imgproc.MARKER_CROSS, 15, 1)

        if (zoomActive) {
            Imgproc.putText(
                frame, "ZOOM ${zoomFactor.toInt()}x",
                Point(10.0, 60.0), Imgproc.FONT_HERSHEY_SIMPLEX, 0.8,
                Scalar(255.0, 200.0, 0.0), 2, Imgproc.LINE_AA
            )
        }

        if (zoomActive != lastZoomFlag) {
            smoothBuf.clear()
            smoothX = null
            smoothY = null
            smoothR = null
            lastZoomFlag = zoomActive
        }

        val (det, stats) = findWhiteBeam(mask, zoomFactor)
        val (nTotal, nArea, nShape) = stats
        mask.release()

        // ---- Stabilize white center & radius (median + EMA alpha=0.25) ----
        var bx = 0.0
        var by = 0.0
        var smoothRadius = 0.0
        if (det != null) {
            missFrames = 0
            val c2f = MatOfPoint2f(*det.hull.toArray())
            val dummyCenter = Point()
            val rr = FloatArray(1)
            Imgproc.minEnclosingCircle(c2f, dummyCenter, rr)
            c2f.release()
            val rawR = rr[0].toDouble()

            if (smoothBuf.size >= 7) smoothBuf.removeFirst()
            smoothBuf.addLast(Triple(det.wx, det.wy, rawR))

            val medX = median(smoothBuf.map { it.first }.sorted())
            val medY = median(smoothBuf.map { it.second }.sorted())
            val medR = median(smoothBuf.map { it.third }.sorted())

            if (smoothX == null || smoothY == null || smoothR == null) {
                smoothX = medX
                smoothY = medY
                smoothR = medR
            } else {
                val alpha = 0.25
                smoothX = alpha * medX + (1.0 - alpha) * smoothX!!
                smoothY = alpha * medY + (1.0 - alpha) * smoothY!!
                smoothR = alpha * medR + (1.0 - alpha) * smoothR!!
            }
            bx = smoothX!!
            by = smoothY!!
            smoothRadius = smoothR!!
        } else {
            missFrames++
            if (missFrames > 8) {
                smoothBuf.clear()
                smoothX = null
                smoothY = null
                smoothR = null
            }
        }

        // ---- Optional Red Border / Halo (REQUIRES a valid white center inside it) ----
        var redDet: RedBorderResult? = null
        val redBorderOn = settings.useRedBorder
        if (redBorderOn && det != null) {
            val maskRedFull = maskRedHalo(hsv)
            val maskRed = if (isCalibrating) {
                maskRedFull
            } else {
                val roiRMask = Mat.zeros(maskRedFull.size(), CvType.CV_8UC1)
                Imgproc.circle(roiRMask, Point(cx.toDouble(), cy.toDouble()), roiR, Scalar(255.0), -1)
                val maskedRed = Mat()
                Core.bitwise_and(maskRedFull, roiRMask, maskedRed)
                roiRMask.release()
                maskRedFull.release()
                maskedRed
            }

            val areaMin = settings.minArea * zoomFactor * zoomFactor
            val rcnts = ArrayList<MatOfPoint>()
            val rHier = Mat()
            Imgproc.findContours(maskRed, rcnts, rHier, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            rHier.release()

            var bestRc: MatOfPoint? = null
            var bestRa = 0.0
            for (rc in rcnts) {
                val ra = Imgproc.contourArea(rc)
                if (ra < areaMin) continue
                val rc2f = MatOfPoint2f(*rc.toArray())
                val inside = Imgproc.pointPolygonTest(rc2f, Point(bx, by), false)
                rc2f.release()
                if (inside >= 0 && ra > bestRa) {
                    bestRa = ra
                    bestRc = rc
                }
            }

            if (bestRc != null) {
                val rcHull = contourToHull(bestRc)
                val rcCenter = weightedCenter(rcHull, maskRed.size())
                if (rcCenter != null) {
                    redDet = RedBorderResult(rcCenter.x, rcCenter.y, rcHull, bestRa)
                    val ri = Point(rcCenter.x.roundToInt().toDouble(), rcCenter.y.roundToInt().toDouble())
                    Imgproc.drawContours(frame, listOf(rcHull), -1, Scalar(0.0, 0.0, 255.0), 2, Imgproc.LINE_AA)
                    val rc2f = MatOfPoint2f(*rcHull.toArray())
                    val rcc = Point()
                    val rcr = FloatArray(1)
                    Imgproc.minEnclosingCircle(rc2f, rcc, rcr)
                    rc2f.release()
                    Imgproc.circle(frame, rcc, rcr[0].roundToInt(), Scalar(255.0, 0.0, 255.0), 2, Imgproc.LINE_AA)
                    Imgproc.drawMarker(frame, ri, Scalar(255.0, 0.0, 255.0), Imgproc.MARKER_TILTED_CROSS, 18, 2, Imgproc.LINE_AA)
                } else {
                    rcHull.release()
                }
            }
            maskRed.release()
        }
        hsv.release()

        // ---- Preview mask (ONLY single largest smoothed white hull; red hull if enabled) ----
        val previewMask = if (redBorderOn) {
            Mat.zeros(fh, fw, CvType.CV_8UC3)
        } else {
            Mat.zeros(fh, fw, CvType.CV_8UC1)
        }
        if (redBorderOn && redDet != null) {
            Imgproc.drawContours(previewMask, listOf(redDet.hull), -1, Scalar(0.0, 0.0, 220.0), 2)
        }

        var justCentered = false
        val infoText: String
        val modeLabel = if (redBorderOn) "White + Red Border" else "White only"
        val zoomTxt = if (zoomActive) " (Zoom ${zoomFactor.toInt()}x)" else ""

        if (det != null) {
            val bi = Point(bx.roundToInt().toDouble(), by.roundToInt().toDouble())
            val ex = bx - cx
            val ey = by - cy
            val dist = hypot(ex, ey)
            val centered = dist <= tol

            val fillScalar = if (redBorderOn) Scalar(255.0, 255.0, 255.0) else Scalar(255.0)
            Imgproc.drawContours(previewMask, listOf(det.hull), -1, fillScalar, -1)

            if (isCalibrating) {
                calibSamples.add(Point(det.wx, det.wy))
            }

            if (centered && !wasCentered) {
                justCentered = true
            }
            wasCentered = centered

            val color = if (centered) Scalar(0.0, 220.0, 0.0) else Scalar(0.0, 60.0, 255.0)
            Imgproc.drawContours(frame, listOf(det.hull), -1, color, 2, Imgproc.LINE_AA)
            Imgproc.circle(frame, bi, smoothRadius.roundToInt() + 6, color, 3, Imgproc.LINE_AA)
            Imgproc.circle(frame, bi, 4, color, -1)

            if (!centered) {
                Imgproc.arrowedLine(
                    frame, bi, Point(cx.toDouble(), cy.toDouble()),
                    Scalar(0.0, 200.0, 255.0), 2, Imgproc.LINE_AA, 0, 0.20
                )
            }

            // ---- HUD ----
            val hudW = min(480, fw - 20)
            val hudH = 100
            val hudX = (fw - hudW) / 2
            val hudY = fh - hudH - 10

            val overlay = frame.clone()
            Imgproc.rectangle(
                overlay,
                Point(hudX.toDouble(), hudY.toDouble()),
                Point((hudX + hudW).toDouble(), (hudY + hudH).toDouble()),
                Scalar(20.0, 20.0, 20.0), -1
            )
            Core.addWeighted(overlay, 0.88, frame, 0.12, 0.0, frame)
            overlay.release()
            Imgproc.rectangle(
                frame,
                Point(hudX.toDouble(), hudY.toDouble()),
                Point((hudX + hudW).toDouble(), (hudY + hudH).toDouble()),
                Scalar(120.0, 120.0, 120.0), 1
            )

            if (centered) {
                Imgproc.putText(
                    frame, "CENTERED",
                    Point((hudX + 110).toDouble(), (hudY + 65).toDouble()),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 1.4, Scalar(0.0, 220.0, 0.0), 3, Imgproc.LINE_AA
                )
                Imgproc.putText(
                    frame, "OK",
                    Point((hudX + 380).toDouble(), (hudY + 65).toDouble()),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0.0, 220.0, 0.0), 2, Imgproc.LINE_AA
                )
            } else {
                Imgproc.putText(
                    frame, "NOT CENTERED",
                    Point((hudX + 115).toDouble(), (hudY + 42).toDouble()),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.9, Scalar(0.0, 60.0, 255.0), 2, Imgproc.LINE_AA
                )
                val dir = buildString {
                    if (ex < -tol) append("LEFT ")
                    else if (ex > tol) append("RIGHT ")
                    if (ey < -tol) append("UP ")
                    else if (ey > tol) append("DOWN ")
                }.trim()
                Imgproc.putText(
                    frame, "$dir  |  ${"%.1f".format(dist)} px",
                    Point((hudX + 80).toDouble(), (hudY + 80).toDouble()),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0.0, 200.0, 255.0), 2, Imgproc.LINE_AA
                )
            }

            var redTxt = ""
            if (redBorderOn && redDet != null) {
                val ri = Point(redDet.rx.roundToInt().toDouble(), redDet.ry.roundToInt().toDouble())
                Imgproc.line(frame, bi, ri, Scalar(255.0, 0.0, 255.0), 1, Imgproc.LINE_AA)
                val wrDx = bx - redDet.rx
                val wrDy = by - redDet.ry
                val wrD = hypot(wrDx, wrDy)
                redTxt = "\n W↔R : dx ${"%+.1f".format(wrDx)} dy ${"%+.1f".format(wrDy)} (${"%.1f".format(wrD)}px)"
            }

            infoText = " Mode: $modeLabel\n" +
                " Size: ${fw}×$fh\n" +
                " dx  : ${"%+.1f".format(ex)} px\n" +
                " dy  : ${"%+.1f".format(ey)} px\n" +
                " Dist: ${"%.1f".format(dist)} px\n" +
                " Area: ${det.hullArea.toInt()} px²\n" +
                " ROI : $roiR px$zoomTxt\n" +
                " ${Translations.t(settings.lang, "blobs")}: $nTotal  (✓ $nArea | ✗ $nShape)$redTxt"

            det.hull.release()
        } else {
            wasCentered = false
            Imgproc.putText(
                frame, "NO WHITE REGION IN ROI",
                Point(10.0, 28.0), Imgproc.FONT_HERSHEY_SIMPLEX, 0.7,
                Scalar(0.0, 60.0, 255.0), 2, Imgproc.LINE_AA
            )
            infoText = " Mode: $modeLabel\n" +
                " Size: ${fw}×$fh\n" +
                " ${Translations.t(settings.lang, "no_laser")}\n" +
                " ROI : $roiR px$zoomTxt\n" +
                " ${Translations.t(settings.lang, "blobs")}: $nTotal  (✓ $nArea | ✗ $nShape)"
        }
        redDet?.hull?.release()

        // ---- Calibration progress / finish ----
        var calibFinished: Pair<Int, Int>? = null
        var calibFailed = false
        if (isCalibrating) {
            val elapsedMs = System.currentTimeMillis() - calibStartMs
            val n = calibSamples.size
            if (elapsedMs >= calibDurationMs && n >= 10) {
                isCalibrating = false
                val avgX = median(calibSamples.map { it.x }.sorted()).roundToInt().coerceIn(0, fw)
                val avgY = median(calibSamples.map { it.y }.sorted()).roundToInt().coerceIn(0, fh)
                settings.centerX = avgX
                settings.centerY = avgY
                calibSamples.clear()
                calibFinished = Pair(avgX, avgY)
            } else if (elapsedMs >= calibDurationMs * 3 && n < 5) {
                isCalibrating = false
                calibSamples.clear()
                calibFailed = true
            } else {
                if (n > 0) {
                    val px = median(calibSamples.map { it.x }.sorted()).roundToInt()
                    val py = median(calibSamples.map { it.y }.sorted()).roundToInt()
                    Imgproc.drawMarker(
                        frame, Point(px.toDouble(), py.toDouble()),
                        Scalar(0.0, 255.0, 255.0), Imgproc.MARKER_TILTED_CROSS, 28, 2, Imgproc.LINE_AA
                    )
                    Imgproc.line(
                        frame, Point(cx.toDouble(), cy.toDouble()),
                        Point(px.toDouble(), py.toDouble()),
                        Scalar(0.0, 200.0, 255.0), 1, Imgproc.LINE_AA
                    )
                }
                val sec = "%.1f".format(elapsedMs / 1000.0)
                Imgproc.putText(
                    frame, "CALIBRATING... $n samples  (${sec}s)",
                    Point(10.0, 90.0), Imgproc.FONT_HERSHEY_SIMPLEX, 0.65,
                    Scalar(255.0, 200.0, 0.0), 2, Imgproc.LINE_AA
                )
            }
        }

        Imgproc.putText(
            frame, "M. teama  |  01093087546",
            Point(10.0, (fh - 10).toDouble()),
            Imgproc.FONT_HERSHEY_SIMPLEX, 0.45, Scalar(150.0, 150.0, 150.0), 1, Imgproc.LINE_AA
        )

        val maskSmall = Mat()
        Imgproc.resize(previewMask, maskSmall, Size(160.0, 120.0))
        previewMask.release()

        return ProcessOutput(frame, maskSmall, infoText, justCentered, calibFinished, calibFailed)
    }

    private fun median(sorted: List<Double>): Double {
        if (sorted.isEmpty()) return 0.0
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}
