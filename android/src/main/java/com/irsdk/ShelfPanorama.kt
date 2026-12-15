package com.irsdk

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

internal object ShelfPanorama {
  private const val CAPTURE_EDGE_FRACTION = 0.25
  private const val LIVE_RETRY_EDGE_FRACTION = 0.30
  private const val FAST_FEATURE_MAX_SIZE = 640
  private const val LIVE_FEATURE_MAX_SIZE = 800
  private const val LIVE_MATCH_POINTS = 96
  private const val STITCH_FAST_FEATURE_MAX_SIZE = 600
  private const val STANDARD_FEATURE_MAX_SIZE = 800

  class InsufficientOverlap(message: String) : IllegalArgumentException(message)

  data class CaptureHint(val reference: Int, val direction: String, val scale: Int, val overlap: Overlap)

  data class Match(val first: Int, val second: Int, val overlap: Double, val confidence: Double)
  data class Result(val bitmap: Bitmap, val matches: List<Match>)
  private data class Frame(val image: Mat, val keys: MatOfKeyPoint, val descriptors: Mat)
  private enum class Edge { TOP, BOTTOM, LEFT, RIGHT }
  private data class Alignment(val transform: Mat, val overlap: Double, val confidence: Double)

  private class Mats : AutoCloseable {
    private val items = mutableListOf<Mat>()
    fun <T : Mat> own(mat: T): T = mat.also { items.add(it) }
    fun mat(): Mat = own(Mat())
    override fun close() = items.asReversed().forEach { it.release() }
  }

  fun stitch(context: Context, imageCount: Int, minimumOverlap: Double, maxSize: Int = 1200, hints: Map<Int, CaptureHint> = emptyMap(), decode: (Int) -> Bitmap): Result {
    check(OpenCVLoader.initLocal()) { "Could not initialize OpenCV for shelf stitching." }
    return Mats().use { scope ->
      val decodeStarted = SystemClock.elapsedRealtime()
      val images = List(imageCount) { index -> decodeFrame(scope, maxSize) { decode(index) } }
      Log.d("IRShelfPanorama", "Stitch decode: ${SystemClock.elapsedRealtime() - decodeStarted} ms")
      val edges = listOf(Edge.TOP to Edge.BOTTOM, Edge.LEFT to Edge.RIGHT, Edge.RIGHT to Edge.LEFT)
      var preferredEdges = edges.first()
      val features = mutableMapOf<Triple<Int, Int, Edge>, Frame>()
      val featureSizes = listOf(STITCH_FAST_FEATURE_MAX_SIZE, STANDARD_FEATURE_MAX_SIZE, maxSize)
        .map { min(it, maxSize) }.distinct()
      fun strip(index: Int, size: Int, edge: Edge): Frame = features.getOrPut(Triple(index, size, edge)) {
        val started = SystemClock.elapsedRealtime()
        describeFeatures(context, scope, images[index], edge, size).also {
          Log.d("IRShelfPanorama", "Stitch SuperPoint photo ${index + 1} $edge strip at ${size}px: ${SystemClock.elapsedRealtime() - started} ms")
        }
      }
      val matchingStarted = SystemClock.elapsedRealtime()
      val transforms = mutableListOf(scope.own(Mat.eye(3, 3, CvType.CV_64F)))
      val matches = mutableListOf<Match>()
      for (index in 1 until images.size) {
        val candidates = (index - 1 downTo 0).toList()
        val edgeOrder = listOf(preferredEdges) + edges.filter { it != preferredEdges }
        fun findAlignment(triedReference: Int?, triedSize: Int?, triedEdges: Pair<Edge, Edge>?): Pair<Int, Alignment>? =
          featureSizes.firstNotNullOfOrNull { size ->
            candidates.firstNotNullOfOrNull { candidate ->
              edgeOrder.firstNotNullOfOrNull edge@{ (from, to) ->
                val facing = from to to
                if (candidate == triedReference && size == triedSize && facing == triedEdges) return@edge null
                matchAlignment(
                  context, strip(index, size, from), strip(candidate, size, to),
                  minimumOverlap, "photo ${index + 1} vs ${candidate + 1} $from/$to ${size}px", facing
                )?.let { alignment ->
                  preferredEdges = facing
                  candidate to alignment
                }
              }
            }
          }
        // Try cheap matches across the sequence before spending time on a
        // higher-resolution search. Earlier frames can bridge shelf columns.
        val hint = hints[index]?.takeIf { it.reference in 0 until index }
        val hintEdges = hint?.let { directionEdges(it.direction) }
        val hintSize = if (hint == null) null
          else if (hint.scale > STANDARD_FEATURE_MAX_SIZE) maxSize else featureSizes.first()
        val reused = hint?.let {
          restoreAlignment(images[index], images[it.reference], it.overlap, minimumOverlap)?.let { alignment ->
            if (hintEdges != null) preferredEdges = hintEdges
            Log.d("IRShelfPanorama", "Reused capture alignment for photo ${index + 1}")
            it.reference to alignment
          }
        }
        val hinted = reused ?: if (hint != null && hintEdges != null && hintSize != null) {
          val (from, to) = hintEdges
          val size = hintSize
          matchAlignment(
            context, strip(index, size, from), strip(hint.reference, size, to),
            minimumOverlap, "photo ${index + 1} capture reference", hintEdges
          )?.let {
            preferredEdges = hintEdges
            hint.reference to it
          }
        } else null
        val previous = hinted ?: findAlignment(hint?.reference, hintSize, hintEdges)
          ?: throw InsufficientOverlap("Photo ${index + 1} has insufficient overlap. Retake with more of the previous shelf visible.")
        val (reference, alignment) = previous
        scope.own(alignment.transform)
        val transform = scope.mat()
        Core.gemm(transforms[reference], alignment.transform, 1.0, scope.mat(), 0.0, transform)
        transforms.add(transform)
        matches.add(Match(reference, index, alignment.overlap, alignment.confidence))
      }
      val correctionStarted = SystemClock.elapsedRealtime()
      Log.d("IRShelfPanorama", "Stitch matching: ${correctionStarted - matchingStarted} ms")
      val corrected = straighten(images, transforms, scope)
      val blendStarted = SystemClock.elapsedRealtime()
      Log.d("IRShelfPanorama", "Stitch perspective correction: ${blendStarted - correctionStarted} ms")
      compose(images, corrected, matches).also {
        Log.d("IRShelfPanorama", "Stitch warp and blend: ${SystemClock.elapsedRealtime() - blendStarted} ms")
      }
    }
  }

  private fun decodeFrame(scope: Mats, maxSize: Int, decode: () -> Bitmap): Mat {
    val image = scope.mat()
    Mats().use { scratch ->
      val rgba = scratch.mat()
      val bitmap = decode()
      try {
        Utils.bitmapToMat(bitmap, rgba)
      } finally {
        bitmap.recycle()
      }
      val scale = min(1.0, maxSize.toDouble() / max(rgba.cols(), rgba.rows()))
      Imgproc.resize(rgba, rgba, Size(), scale, scale, Imgproc.INTER_AREA)
      Imgproc.cvtColor(rgba, image, Imgproc.COLOR_RGBA2RGB)
    }
    return image
  }

  private fun describeFeatures(
    context: Context, scope: Mats, image: Mat, edge: Edge, maxSize: Int, live: Boolean = false, edgeFraction: Double = CAPTURE_EDGE_FRACTION
  ): Frame = Mats().use { scratch ->
    val bounds = captureEdgeBounds(image, edge, edgeFraction)
    val keys = scope.own(MatOfKeyPoint())
    val descriptors = scope.mat()
    if (bounds.width > 0 && bounds.height > 0) {
      val colorStrip = scratch.own(image.submat(bounds))
      val strip = scratch.mat()
      Imgproc.cvtColor(colorStrip, strip, Imgproc.COLOR_RGB2GRAY)
      val scale = min(1.0, maxSize.toDouble() / max(strip.cols(), strip.rows()))
      val input = if (scale < 1.0) scratch.mat().also {
        Imgproc.resize(strip, it, Size(), scale, scale, Imgproc.INTER_AREA)
      } else strip
      if (live) ShelfLightGlue.describeLive(context, input, keys, descriptors)
      else ShelfLightGlue.describe(context, input, keys, descriptors)
      val scaleX = bounds.width.toDouble() / input.cols()
      val scaleY = bounds.height.toDouble() / input.rows()
      val points = keys.toArray()
      points.forEach { point ->
        point.pt.x = (point.pt.x + 0.5) * scaleX - 0.5 + bounds.x
        point.pt.y = (point.pt.y + 0.5) * scaleY - 0.5 + bounds.y
      }
      keys.fromArray(*points)
    }
    Frame(image, keys, descriptors)
  }

  // The serialized overlap executor alternates between the preview and retry scales.
  private data class CachedReference(val scope: Mats, val frame: Frame)
  private data class ReferenceKey(val path: String, val decodeSize: Int, val featureSize: Int, val edge: Edge, val live: Boolean, val edgeFraction: Double)
  private val referenceFrames = LinkedHashMap<ReferenceKey, CachedReference>(3, 0.75f, true)

  data class Overlap(
    val percent: Double, val drift: Double, val confidence: Double, val normalizedTransform: DoubleArray
  )

  fun checkPair(
    context: Context, reference: String, direction: String, minimumOverlap: Double, maxSize: Int,
    allowFullPointRetry: Boolean, live: Boolean, trace: (String) -> Unit, stronger: Boolean = false, decode: (Boolean) -> Bitmap
  ): Overlap? {
    check(OpenCVLoader.initLocal()) { "Could not initialize shelf alignment." }
    val edges = directionEdges(direction) ?: throw IllegalArgumentException("Unknown capture direction")
    val featureMaxSize = when {
      live -> LIVE_FEATURE_MAX_SIZE
      maxSize <= STANDARD_FEATURE_MAX_SIZE -> FAST_FEATURE_MAX_SIZE
      else -> maxSize
    }
    val edgeFraction = if (live && stronger) LIVE_RETRY_EDGE_FRACTION else CAPTURE_EDGE_FRACTION
    val key = ReferenceKey(reference, maxSize, featureMaxSize, edges.second, live, edgeFraction)
    trace("reference cache hit=${referenceFrames.containsKey(key)} scale=$maxSize featureScale=$featureMaxSize edgeFraction=$edgeFraction")
    val referenceStarted = android.os.SystemClock.elapsedRealtime()
    val referenceFrame = referenceFrames[key] ?: run {
      val next = Mats()
      val frame = try {
        describeFeatures(context, next, decodeFrame(next, maxSize) { decode(true) }, edges.second, featureMaxSize, live, edgeFraction)
      } catch (error: Throwable) {
        next.close()
        throw error
      }
      CachedReference(next, frame).also {
        referenceFrames[key] = it
        if (referenceFrames.size > 3) {
          val entries = referenceFrames.entries.iterator()
          val expired = entries.next().value
          entries.remove()
          expired.scope.close()
        }
      }
    }
    return Mats().use { scope ->
      val target = referenceFrame.frame
      val sourceStarted = android.os.SystemClock.elapsedRealtime()
      trace("reference preparation ms=${sourceStarted - referenceStarted}")
      val source = describeFeatures(context, scope, decodeFrame(scope, maxSize) { decode(false) }, edges.first, featureMaxSize, live, edgeFraction)
      trace("current photo preparation ms=${android.os.SystemClock.elapsedRealtime() - sourceStarted}")
      val alignment = (if (live) {
        val liveAttempt = "live XFeat LighterGlue"
        val initialPointLimit = if (stronger) ShelfLightGlue.FAST_POINTS else LIVE_MATCH_POINTS
        align(context, source, target, minimumOverlap, liveAttempt, edges, initialPointLimit, trace, useLiveModel = true)
          ?: if (stronger && max(source.descriptors.rows(), target.descriptors.rows()) > ShelfLightGlue.FAST_POINTS) {
            trace("strong live retry: expanding point cap ${ShelfLightGlue.FAST_POINTS} -> ${ShelfLightGlue.MAX_POINTS}")
            align(context, source, target, minimumOverlap, liveAttempt, edges, ShelfLightGlue.MAX_POINTS, trace, useLiveModel = true)
          } else null
      } else {
        matchAlignment(context, source, target, minimumOverlap, "capture LightGlue", edges, allowFullPointRetry, trace)
      }) ?: return@use null
      scope.own(alignment.transform)
      val center = scope.own(MatOfPoint2f(Point(source.image.cols() / 2.0, source.image.rows() / 2.0)))
      val mapped = scope.own(MatOfPoint2f())
      Core.perspectiveTransform(center, mapped, alignment.transform)
      val point = mapped.toArray().single()
      val drift = if (direction == "down") point.x / target.image.cols() - 0.5
        else point.y / target.image.rows() - 0.5
      val coefficients = DoubleArray(9)
      alignment.transform.get(0, 0, coefficients)
      val sourceScale = doubleArrayOf(source.image.cols().toDouble(), source.image.rows().toDouble(), 1.0)
      val targetScale = doubleArrayOf(target.image.cols().toDouble(), target.image.rows().toDouble(), 1.0)
      val normalized = DoubleArray(9) { i -> coefficients[i] * sourceScale[i % 3] / targetScale[i / 3] }
      Overlap(alignment.overlap, drift, alignment.confidence, normalized)
    }
  }

  private fun restoreAlignment(
    source: Mat, target: Mat, overlap: Overlap, minimumOverlap: Double
  ): Alignment? = Mats().use { scratch ->
    val sourceScale = doubleArrayOf(source.cols().toDouble(), source.rows().toDouble(), 1.0)
    val targetScale = doubleArrayOf(target.cols().toDouble(), target.rows().toDouble(), 1.0)
    val values = DoubleArray(9) { i -> overlap.normalizedTransform[i] * targetScale[i / 3] / sourceScale[i % 3] }
    if (values.any { !it.isFinite() }) return@use null

    // A projective pole within the source frame makes this warp unsafe.
    val depths = corners(source).map { values[6] * it.x + values[7] * it.y + values[8] }
    if (!(depths.all { it > 1e-6 } || depths.all { it < -1e-6 })) return@use null

    val transform = scratch.own(Mat(3, 3, CvType.CV_64F))
    transform.put(0, 0, *values)
    val projected = project(source, transform, scratch)
    if (projected.toArray().any { !it.x.isFinite() || !it.y.isFinite() }) return@use null
    val area = Imgproc.contourArea(projected, true)
    if (area !in source.total() * 0.35..source.total() * 2.8) return@use null
    val polygon = scratch.own(org.opencv.core.MatOfPoint(*projected.toArray()))
    if (!Imgproc.isContourConvex(polygon)) return@use null
    val targetCorners = scratch.own(MatOfPoint2f(*corners(target)))
    val shared = Imgproc.intersectConvexConvex(projected, targetCorners, scratch.mat())
    val percent = shared * 100.0 / min(area, target.total().toDouble())
    if (!percent.isFinite() || percent < minimumOverlap) return@use null
    Alignment(transform.clone(), percent.coerceAtMost(100.0), overlap.confidence)
  }

  private fun directionEdges(direction: String): Pair<Edge, Edge>? = when (direction) {
    "down" -> Edge.TOP to Edge.BOTTOM
    "left" -> Edge.RIGHT to Edge.LEFT
    "right" -> Edge.LEFT to Edge.RIGHT
    else -> null
  }

  private fun corners(image: Mat) = arrayOf(
    Point(0.0, 0.0), Point(image.cols().toDouble(), 0.0),
    Point(image.cols().toDouble(), image.rows().toDouble()), Point(0.0, image.rows().toDouble())
  )

  private fun project(image: Mat, transform: Mat, scope: Mats): MatOfPoint2f {
    val points = scope.own(MatOfPoint2f(*corners(image)))
    val projected = scope.own(MatOfPoint2f())
    Core.perspectiveTransform(points, projected, transform)
    return projected
  }

  private fun matchAlignment(
    context: Context, source: Frame, target: Frame, minimumOverlap: Double,
    attempt: String, edges: Pair<Edge, Edge>, allowFullPointRetry: Boolean = true, trace: ((String) -> Unit)? = null
  ): Alignment? =
    align(context, source, target, minimumOverlap, attempt, edges, ShelfLightGlue.FAST_POINTS, trace)
      ?: if (allowFullPointRetry &&
        max(source.descriptors.rows(), target.descriptors.rows()) > ShelfLightGlue.FAST_POINTS
      ) {
        align(context, source, target, minimumOverlap, attempt, edges, ShelfLightGlue.MAX_POINTS, trace)
      } else null

  private fun align(
    context: Context, source: Frame, target: Frame, minimumOverlap: Double,
    attempt: String, edges: Pair<Edge, Edge>, maxPoints: Int, trace: ((String) -> Unit)?, useLiveModel: Boolean = false
  ): Alignment? = Mats().use { scope ->
    fun reject(reason: String): Alignment? {
      trace?.invoke("cap=$maxPoints rejected: $reason")
      Log.d("IRShelfPanorama", "$attempt rejected: $reason")
      return null
    }
    if (source.descriptors.rows() < 12 || target.descriptors.rows() < 12) {
      return@use reject("too few descriptors: ${source.descriptors.rows()}/${target.descriptors.rows()}")
    }
    val sourceKeys = source.keys.toArray()
    val targetKeys = target.keys.toArray()
    val started = android.os.SystemClock.elapsedRealtime()
    val good = ShelfLightGlue.match(context, source.image, sourceKeys, source.descriptors,
      target.image, targetKeys, target.descriptors, maxPoints, useLiveModel, edges.first == Edge.TOP)
      .sortedBy { it.distance }.distinctBy { it.trainIdx }
    val matchMs = android.os.SystemClock.elapsedRealtime() - started
    trace?.invoke("${if (useLiveModel) "LighterGlue" else "LightGlue"} cap=$maxPoints ms=$matchMs matches=${good.size}")
    Log.d("IRShelfPanorama", "$attempt LightGlue cap=$maxPoints took $matchMs ms")
    if (good.size < 12) return@use reject("only ${good.size} distinct matches")
    val from = scope.own(MatOfPoint2f(*good.map { sourceKeys[it.queryIdx].pt }.toTypedArray()))
    val to = scope.own(MatOfPoint2f(*good.map { targetKeys[it.trainIdx].pt }.toTypedArray()))
    val inliers = scope.mat()
    val reprojectionThreshold = if (useLiveModel) 4.0 else 3.0
    var homography = scope.own(Calib3d.findHomography(from, to, Calib3d.RANSAC, reprojectionThreshold, inliers))
    var count = if (homography.empty()) 0 else Core.countNonZero(inliers)
    val minimumInlierRatio = if (useLiveModel) 0.25 else 0.35
    val requiredInliers = max(12, ceil(good.size * minimumInlierRatio).toInt())
    if (count < requiredInliers && useLiveModel && maxPoints >= ShelfLightGlue.FAST_POINTS) {
      // Stronger live passes have confidence-ranked matches. Estimate again
      // from that ordering and validate against the full selected match set.
      val rankedInliers = scope.mat()
      val ranked = scope.own(Calib3d.findHomography(from, to, Calib3d.USAC_PROSAC, reprojectionThreshold, rankedInliers))
      val rankedCount = if (ranked.empty()) 0 else Core.countNonZero(rankedInliers)
      trace?.invoke("confidence-ranked retry: $rankedCount/${good.size} inliers")
      if (rankedCount > count) {
        homography = ranked
        count = rankedCount
      }
    }
    if (homography.empty()) return@use reject("homography could not be estimated")
    if (count < requiredInliers) {
      return@use reject("only $count/${good.size} RANSAC inliers")
    }
    val projected = project(source.image, homography, scope)
    val area = Imgproc.contourArea(projected, true)
    val sourceArea = source.image.total().toDouble()
    val polygon = projected.toArray()
    if (polygon.any { !it.x.isFinite() || !it.y.isFinite() } ||
      area !in (sourceArea * 0.35)..(sourceArea * 2.8)) return@use reject("invalid projected frame area: $area")
    val contour = scope.own(org.opencv.core.MatOfPoint(*polygon))
    if (!Imgproc.isContourConvex(contour)) return@use reject("non-convex projected frame")
    val targetCorners = scope.own(MatOfPoint2f(*corners(target.image)))
    val sharedArea = Imgproc.intersectConvexConvex(projected, targetCorners, scope.mat())
    val overlap = sharedArea.toDouble() / min(area, target.image.total().toDouble()) * 100
    if (overlap < minimumOverlap) return@use reject("overlap $overlap% below $minimumOverlap%")
    val sourceEdge = edges.first
    val center = scope.own(MatOfPoint2f(Point(source.image.cols() / 2.0, source.image.rows() / 2.0)))
    val mapped = scope.own(MatOfPoint2f())
    Core.perspectiveTransform(center, mapped, homography)
    val point = mapped.toArray().single()
    val dx = point.x - target.image.cols() / 2.0
    val dy = point.y - target.image.rows() / 2.0
    val directionMatches = when (sourceEdge) {
      Edge.TOP -> dy >= target.image.rows() * 0.15 && kotlin.math.abs(dx) <= dy
      Edge.LEFT -> dx >= target.image.cols() * 0.15 && kotlin.math.abs(dy) <= dx
      Edge.RIGHT -> -dx >= target.image.cols() * 0.15 && kotlin.math.abs(dy) <= -dx
      Edge.BOTTOM -> false
    }
    if (!directionMatches) return@use reject("projected frame moved in the wrong direction")
    val pixelCheckStarted = SystemClock.elapsedRealtime()
    val agreement = pixelAgreement(source.image, target.image, homography, scope, edges)
    trace?.invoke("pixel agreement ms=${SystemClock.elapsedRealtime() - pixelCheckStarted}, score=$agreement")
    if (agreement < 0.35) return@use reject("pixel agreement $agreement below 0.35")
    trace?.invoke("cap=$maxPoints accepted: overlap=$overlap inliers=$count/${good.size} pixelAgreement=$agreement")
    Alignment(homography.clone(), overlap.coerceAtMost(100.0), count.toDouble() / good.size)
  }

  private fun captureEdgeBounds(image: Mat, edge: Edge, fraction: Double = CAPTURE_EDGE_FRACTION): Rect {
    val width = (image.cols() * fraction).toInt()
    val height = (image.rows() * fraction).toInt()
    return when (edge) {
      Edge.TOP -> Rect(0, 0, image.cols(), height)
      Edge.BOTTOM -> Rect(0, image.rows() - height, image.cols(), height)
      Edge.LEFT -> Rect(0, 0, width, image.rows())
      Edge.RIGHT -> Rect(image.cols() - width, 0, width, image.rows())
    }
  }

  private fun fillCaptureEdge(mask: Mat, edge: Edge, scope: Mats) {
    scope.own(mask.submat(captureEdgeBounds(mask, edge))).setTo(Scalar(255.0))
  }

  // Compare luminance only where both aligned photos have valid pixels.
  private fun pixelAgreement(source: Mat, target: Mat, transform: Mat, scope: Mats, captureEdges: Pair<Edge, Edge>): Double {
    val targetStrip = captureEdgeBounds(target, captureEdges.second)
    if (targetStrip.width == 0 || targetStrip.height == 0) return 0.0

    // Leave room for the erosion kernel at internal strip edges. At a photo
    // edge, keep OpenCV's original border handling by clipping to the photo.
    val radius = 2
    val left = max(0, targetStrip.x - radius)
    val top = max(0, targetStrip.y - radius)
    val right = min(target.cols(), targetStrip.x + targetStrip.width + radius)
    val bottom = min(target.rows(), targetStrip.y + targetStrip.height + radius)
    val warpSize = Size((right - left).toDouble(), (bottom - top).toDouble())
    val localStrip = Rect(targetStrip.x - left, targetStrip.y - top, targetStrip.width, targetStrip.height)
    val shift = scope.own(Mat.eye(3, 3, CvType.CV_64F))
    shift.put(0, 2, -left.toDouble())
    shift.put(1, 2, -top.toDouble())
    val stripTransform = scope.mat()
    Core.gemm(shift, transform, 1.0, scope.mat(), 0.0, stripTransform)

    val sourceGray = scope.mat()
    val targetGray = scope.mat()
    val warped = scope.mat()
    val mask = scope.mat()
    Imgproc.cvtColor(source, sourceGray, Imgproc.COLOR_RGB2GRAY)
    Imgproc.cvtColor(scope.own(target.submat(targetStrip)), targetGray, Imgproc.COLOR_RGB2GRAY)
    Imgproc.warpPerspective(sourceGray, warped, stripTransform, warpSize)
    val sourceMask = scope.own(Mat.zeros(source.size(), CvType.CV_8UC1))
    fillCaptureEdge(sourceMask, captureEdges.first, scope)
    Imgproc.warpPerspective(sourceMask, mask, stripTransform, warpSize, Imgproc.INTER_NEAREST)
    val targetMask = scope.own(Mat.zeros(warpSize, CvType.CV_8UC1))
    scope.own(targetMask.submat(localStrip)).setTo(Scalar(255.0))
    Core.bitwise_and(mask, targetMask, mask)
    val kernel = scope.own(Mat.ones(radius * 2 + 1, radius * 2 + 1, CvType.CV_8UC1))
    Imgproc.erode(mask, mask, kernel)
    val size = targetStrip.width * targetStrip.height
    val first = ByteArray(size)
    val second = ByteArray(size)
    val valid = ByteArray(size)
    targetGray.get(0, 0, first)
    scope.own(warped.submat(localStrip)).get(0, 0, second)
    scope.own(mask.submat(localStrip)).get(0, 0, valid)
    var count = 0
    var sumA = 0.0
    var sumB = 0.0
    var squareA = 0.0
    var squareB = 0.0
    var product = 0.0
    for (index in valid.indices) {
      if (valid[index] == 0.toByte()) continue
      val a = (first[index].toInt() and 255).toDouble()
      val b = (second[index].toInt() and 255).toDouble()
      count++
      sumA += a
      sumB += b
      squareA += a * a
      squareB += b * b
      product += a * b
    }
    if (count < 400) return 0.0
    val denominator = kotlin.math.sqrt(
      (squareA - sumA * sumA / count) * (squareB - sumB * sumB / count)
    )
    return if (denominator > 0) (product - sumA * sumB / count) / denominator else 0.0
  }

  private data class Rail(val center: Point, val slope: Double, val length: Double)

  // Estimate a common horizontal vanishing point in the stitched coordinate system.
  private fun straighten(images: List<Mat>, transforms: List<Mat>, scope: Mats): List<Mat> {
    val corners = images.indices.map { project(images[it], transforms[it], scope).toArray() }
    val bounds = corners.flatMap { it.toList() }
    if (bounds.any { !it.x.isFinite() || !it.y.isFinite() }) return transforms
    val centerX = (bounds.minOf { it.x } + bounds.maxOf { it.x }) / 2
    val centerY = (bounds.minOf { it.y } + bounds.maxOf { it.y }) / 2
    val width = bounds.maxOf { it.x } - bounds.minOf { it.x }
    if (width <= 0.0) return transforms

    val rails = images.indices.flatMap { index ->
      Mats().use { scratch ->
        val image = images[index]
        val gray = scratch.mat()
        Imgproc.cvtColor(image, gray, Imgproc.COLOR_RGB2GRAY)
        val edges = scratch.mat()
        Imgproc.Canny(gray, edges, 60.0, 160.0)
        val lines = scratch.mat()
        Imgproc.HoughLinesP(edges, lines, 1.0, Math.PI / 180, 45, image.cols() * 0.22, 15.0)
        val segments = (0 until lines.rows()).map { lines.get(it, 0) }.filter { line ->
          abs(line[3] - line[1]) <= 0.45 * abs(line[2] - line[0])
        }.sortedByDescending { abs(it[2] - it[0]) }.take(24)
        if (segments.isEmpty()) return@use emptyList()
        val pts = scratch.own(MatOfPoint2f(*segments.flatMap { line ->
          listOf(Point(line[0], line[1]), Point(line[2], line[3]))
        }.toTypedArray()))
        val mapped = scratch.own(MatOfPoint2f())
        Core.perspectiveTransform(pts, mapped, transforms[index])
        mapped.toArray().asList().chunked(2).mapNotNull { (a, b) ->
          val dx = b.x - a.x
          val slope = (b.y - a.y) / dx
          if (!slope.isFinite() || abs(slope) > 0.45 || abs(dx) < 24) null
          else Rail(Point((a.x + b.x) / 2 - centerX, (a.y + b.y) / 2 - centerY), slope, abs(dx))
        }
      }
    }.sortedByDescending { it.length }.take(96)
    fun skip(reason: String): List<Mat> {
      Log.d("IRShelfPanorama", "Shelf straightening skipped: $reason")
      return transforms
    }
    if (rails.size < 6) return skip("only ${rails.size} rail segments")

    // Each rail satisfies slope = tilt + perspective * (y - slope * x).
    val observations = rails.map { it.center.y - it.slope * it.center.x }
    val minRailSpread = max(35.0, (bounds.maxOf { it.y } - bounds.minOf { it.y }) * 0.18)
    // Keep the projective denominator above 0.35 across the canvas.
    val maxPerspective = 1.3 / width
    val candidates = mutableListOf(0.0 to 0.0)
    for (i in rails.indices) {
      for (j in 0 until i) {
        val separation = observations[i] - observations[j]
        if (abs(separation) < minRailSpread) continue
        val perspective = ((rails[i].slope - rails[j].slope) / separation)
          .coerceIn(-maxPerspective, maxPerspective)
        val tilt = ((rails[i].slope + rails[j].slope -
          perspective * (observations[i] + observations[j])) / 2)
        if (abs(tilt) <= 0.25) candidates.add(perspective to tilt)
      }
    }
    val tolerance = 0.035
    val totalLength = rails.sumOf { it.length }
    fun error(perspective: Double, tilt: Double) = rails.indices.sumOf { i ->
      val residual = (rails[i].slope - tilt - perspective * observations[i]).coerceIn(-tolerance, tolerance)
      rails[i].length * residual * residual
    }
    val baseline = error(0.0, 0.0)
    val (perspective, tilt) = candidates.minBy { error(it.first, it.second) }
    val corrected = error(perspective, tilt)
    val agreeing = rails.indices.filter { abs(rails[it].slope - tilt - perspective * observations[it]) <= tolerance }
    if (agreeing.size < 4 || agreeing.sumOf { rails[it].length } < totalLength * 0.45 ||
      agreeing.maxOf { observations[it] } - agreeing.minOf { observations[it] } < minRailSpread ||
      baseline <= totalLength * 0.004 * 0.004 || corrected > baseline * 0.84
    ) return skip("rail agreement too weak, segments=${rails.size}")

    val shift = scope.own(Mat.eye(3, 3, CvType.CV_64F))
    shift.put(0, 2, -centerX)
    shift.put(1, 2, -centerY)
    val correction = scope.own(Mat.eye(3, 3, CvType.CV_64F))
    correction.put(1, 0, -tilt)
    correction.put(2, 0, perspective)
    val rectification = scope.mat()
    val empty = scope.mat()
    Core.gemm(correction, shift, 1.0, empty, 0.0, rectification)
    val rectified = transforms.map { transform ->
      scope.mat().also { Core.gemm(rectification, transform, 1.0, empty, 0.0, it) }
    }
    val projected = images.indices.flatMap { project(images[it], rectified[it], scope).toArray().toList() }
    if (projected.any { !it.x.isFinite() || !it.y.isFinite() }) return transforms
    val newWidth = ceil(projected.maxOf { it.x }) - floor(projected.minOf { it.x })
    val newHeight = ceil(projected.maxOf { it.y }) - floor(projected.minOf { it.y })
    if (newWidth !in 1.0..24000.0 || newHeight !in 1.0..24000.0) return skip("invalid corrected dimensions")
    Log.d("IRShelfPanorama", "Shelf straightening applied: ${agreeing.size}/${rails.size} rail segments, taper=${perspective * width}")
    return rectified
  }

  private fun compose(images: List<Mat>, transforms: List<Mat>, matches: List<Match>): Result {
    return Mats().use { scope ->
      val bounds = images.indices.map { index ->
        Mats().use { scratch -> project(images[index], transforms[index], scratch).toArray() }
      }.flatMap { it.toList() }
      check(bounds.all { it.x.isFinite() && it.y.isFinite() }) { "Invalid panorama alignment." }
      val left = floor(bounds.minOf { it.x })
      val top = floor(bounds.minOf { it.y })
      val width = ceil(bounds.maxOf { it.x } - left)
      val height = ceil(bounds.maxOf { it.y } - top)
      check(width in 1.0..24000.0 && height in 1.0..24000.0) { "Panorama dimensions are invalid." }
      val scale = min(1.0, kotlin.math.sqrt(5_000_000.0 / (width * height)))
      val canvas = Size(ceil(width * scale), ceil(height * scale))
      val offset = scope.own(Mat.eye(3, 3, CvType.CV_64F))
      offset.put(0, 0, scale, 0.0, -left * scale, 0.0, scale, -top * scale, 0.0, 0.0, 1.0)
      val output = scope.own(Mat.zeros(canvas, CvType.CV_8UC3))
      val occupied = scope.own(Mat.zeros(canvas, CvType.CV_8UC1))
      for (index in images.indices) {
        Mats().use { scratch ->
          val image = images[index]
          val transform = scratch.mat()
          Core.gemm(offset, transforms[index], 1.0, scratch.mat(), 0.0, transform)
          val warped = scratch.mat()
          Imgproc.warpPerspective(image, warped, transform, canvas)
          val sourceMask = scratch.own(Mat(image.size(), CvType.CV_8UC1, Scalar(255.0)))
          val mask = scratch.mat()
          Imgproc.warpPerspective(sourceMask, mask, transform, canvas, Imgproc.INTER_NEAREST)
          val overlap = scratch.mat()
          Core.bitwise_and(mask, occupied, overlap)
          if (Core.countNonZero(overlap) == 0) {
            warped.copyTo(output, mask)
          } else {
            val roi = Imgproc.boundingRect(overlap)
            val oldPixels = scratch.own(output.submat(roi))
            val newPixels = scratch.own(warped.submat(roi))
            val shared = scratch.own(overlap.submat(roi))
            blend(oldPixels, newPixels, occupied, mask, roi, shared)
            val onlyNew = scratch.mat()
            Core.bitwise_xor(mask, overlap, onlyNew)
            warped.copyTo(output, onlyNew)
          }
          Core.bitwise_or(mask, occupied, occupied)
        }
      }
      val bitmap = Bitmap.createBitmap(output.cols(), output.rows(), Bitmap.Config.ARGB_8888)
      try {
        Utils.matToBitmap(output, bitmap)
        Result(bitmap, matches)
      } catch (error: Throwable) {
        bitmap.recycle()
        throw error
      }
    }
  }

  private fun blend(old: Mat, new: Mat, oldMask: Mat, newMask: Mat, roi: Rect, shared: Mat) {
    Mats().use { scope ->
      fun distance(mask: Mat): Mat {
        val padded = scope.mat()
        Core.copyMakeBorder(mask, padded, 1, 1, 1, 1, Core.BORDER_CONSTANT, Scalar(0.0))
        val distances = scope.mat()
        Imgproc.distanceTransform(padded, distances, Imgproc.DIST_L2, 3)
        return scope.own(distances.submat(Rect(roi.x + 1, roi.y + 1, roi.width, roi.height)))
      }
      val weight = scope.mat()
      Core.compare(distance(oldMask), distance(newMask), weight, Core.CMP_GE)
      weight.convertTo(weight, CvType.CV_32F, 1.0 / 255)
      val oldPyramid = mutableListOf(scope.mat().also { old.convertTo(it, CvType.CV_32F) })
      val newPyramid = mutableListOf(scope.mat().also { new.convertTo(it, CvType.CV_32F) })
      val weights = mutableListOf(weight)
      repeat(4) {
        if (min(weights.last().rows(), weights.last().cols()) < 16) return@repeat
        oldPyramid.add(scope.mat().also { Imgproc.pyrDown(oldPyramid.last(), it) })
        newPyramid.add(scope.mat().also { Imgproc.pyrDown(newPyramid.last(), it) })
        weights.add(scope.mat().also { Imgproc.pyrDown(weights.last(), it) })
      }
      var merged: Mat? = null
      for (level in weights.indices.reversed()) {
        val oldLevel = oldPyramid[level]
        val newLevel = newPyramid[level]
        Mats().use { scratch ->
          val oldBand = scratch.mat()
          val newBand = scratch.mat()
          if (level == weights.lastIndex) {
            oldLevel.copyTo(oldBand)
            newLevel.copyTo(newBand)
          } else {
            Imgproc.pyrUp(oldPyramid[level + 1], oldBand, oldLevel.size())
            Imgproc.pyrUp(newPyramid[level + 1], newBand, newLevel.size())
            Core.subtract(oldLevel, oldBand, oldBand)
            Core.subtract(newLevel, newBand, newBand)
          }
          val rgbWeight = scratch.mat()
          Imgproc.cvtColor(weights[level], rgbWeight, Imgproc.COLOR_GRAY2RGB)
          val band = scope.mat()
          Core.subtract(oldBand, newBand, band)
          Core.multiply(band, rgbWeight, band)
          Core.add(newBand, band, band)
          merged?.let {
            val expanded = scratch.mat()
            Imgproc.pyrUp(it, expanded, band.size())
            Core.add(expanded, band, band)
          }
          merged = band
        }
      }
      val pixels = scope.mat()
      checkNotNull(merged).convertTo(pixels, CvType.CV_8U)
      pixels.copyTo(old, shared)
    }
  }
}
