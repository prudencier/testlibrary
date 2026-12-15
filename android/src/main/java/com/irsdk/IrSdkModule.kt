package com.irsdk

import android.content.ClipData
import android.content.ContentValues
import android.content.Intent
import android.graphics.BitmapFactory
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.MediaScannerConnection
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.Promise
import java.io.File
import java.util.UUID
import java.io.FileOutputStream
import java.util.concurrent.Executors

class IrSdkModule(reactContext: ReactApplicationContext) :
  NativeIrSdkSpec(reactContext) {

  private data class CaptureReference(
    val source: StitchInput, val target: StitchInput, val direction: String, val scale: Int,
    val overlap: ShelfPanorama.Overlap
  )
  private data class StitchInput(val path: String, val size: Long, val modifiedAt: Long)
  private fun stitchInput(path: String): StitchInput {
    val file = File(path)
    return StitchInput(path, file.length(), file.lastModified())
  }
  private data class CachedPanorama(
    val inputs: List<StitchInput>,
    val minimumOverlap: Double,
    val orientation: String?,
    val file: File,
    val matches: List<ShelfPanorama.Match>
  )
  private val overlapGeneration = java.util.concurrent.atomic.AtomicLong()
  private val captureReferences = LinkedHashMap<String, CaptureReference>()
  // Accessed on panoramaExecutor, which also serializes simultaneous requests.
  private var cachedPanorama: CachedPanorama? = null

  /**
   * Vision Camera may store the sensor pixels unrotated and describe the
   * intended display rotation in EXIF. BitmapFactory ignores that metadata.
   * Normalize it before processing because a newly encoded crop no longer
   * carries the source EXIF orientation.
   */
  private fun decodeOrientedBitmap(path: String, maxEdge: Int? = null, orientationOverride: Int? = null): Bitmap {
    val options = BitmapFactory.Options()
    if (maxEdge != null) {
      options.inJustDecodeBounds = true
      BitmapFactory.decodeFile(path, options)
      options.inJustDecodeBounds = false
      options.inSampleSize = 1
      val edge = maxOf(options.outWidth, options.outHeight)
      while (edge / options.inSampleSize > maxEdge * 2) options.inSampleSize *= 2
    }
    val source = BitmapFactory.decodeFile(path, options)
      ?: throw IllegalArgumentException("Unable to decode image")
    val orientation = orientationOverride ?: readExifOrientation(path)
    val matrix = Matrix()
    when (orientation) {
      ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
      ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
      ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.setScale(1f, -1f)
      ExifInterface.ORIENTATION_TRANSPOSE -> {
        matrix.setRotate(90f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
      ExifInterface.ORIENTATION_TRANSVERSE -> {
        matrix.setRotate(-90f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(-90f)
      else -> return source
    }
    val normalized = Bitmap.createBitmap(
      source,
      0,
      0,
      source.width,
      source.height,
      matrix,
      true
    )
    if (normalized !== source) source.recycle()
    return normalized
  }

  private fun readExifOrientation(path: String): Int = try {
    ExifInterface(path).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
  } catch (_: Exception) {
    ExifInterface.ORIENTATION_NORMAL
  }

  private fun resolveOrientation(tag: Int, width: Int, height: Int, landscape: Boolean): Int {
    val pixelsAreLandscape = width > height
    val validTag = tag in ExifInterface.ORIENTATION_NORMAL..ExifInterface.ORIENTATION_ROTATE_270
    val swapsDimensions = tag in ExifInterface.ORIENTATION_TRANSPOSE..ExifInterface.ORIENTATION_ROTATE_270
    if (validTag && (pixelsAreLandscape != swapsDimensions) == landscape) return tag
    return when {
      pixelsAreLandscape == landscape -> ExifInterface.ORIENTATION_NORMAL
      pixelsAreLandscape -> ExifInterface.ORIENTATION_ROTATE_270
      else -> ExifInterface.ORIENTATION_ROTATE_90
    }
  }

  override fun multiply(a: Double, b: Double): Double {
    return a * b
  }

  override fun ensureExifOrientation(
    uri: String,
    orientation: String,
    width: Double,
    height: Double,
    promise: Promise
  ) {
    try {
      val path = uri.removePrefix("file://")
      val file = File(path)
      if (!file.exists()) throw IllegalArgumentException("Image file does not exist: $uri")

      val exif = ExifInterface(path)
      val currentOrientation = exif.getAttributeInt(
        ExifInterface.TAG_ORIENTATION,
        ExifInterface.ORIENTATION_UNDEFINED
      )
      // Queued JPEGs may have no capture metadata. Preserve their display orientation.
      if (orientation == "preserve") {
        if (currentOrientation in ExifInterface.ORIENTATION_NORMAL..ExifInterface.ORIENTATION_ROTATE_270) {
          promise.resolve(currentOrientation)
        } else {
          writeUprightExif(file)
          promise.resolve(ExifInterface.ORIENTATION_NORMAL)
        }
        return
      }

      val normalizedExpectedOrientation = orientation.lowercase()
      if (normalizedExpectedOrientation != "portrait" && normalizedExpectedOrientation != "landscape") {
        throw IllegalArgumentException("Unsupported capture orientation: $orientation")
      }

      if (!width.isFinite() || !height.isFinite() || width <= 0 || height <= 0) {
        throw IllegalArgumentException("Unable to read captured image dimensions")
      }

      val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
      BitmapFactory.decodeFile(path, bounds)
      require(bounds.outWidth > 0 && bounds.outHeight > 0) {
        "Unable to read captured JPEG dimensions"
      }
      val resolvedOrientation = resolveOrientation(
        currentOrientation, bounds.outWidth, bounds.outHeight, normalizedExpectedOrientation == "landscape"
      )

      // Persist an explicit tag even when the vendor reports a default value.
      exif.setAttribute(ExifInterface.TAG_ORIENTATION, resolvedOrientation.toString())
      exif.saveAttributes()
      val verifiedOrientation = ExifInterface(path).getAttributeInt(
        ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_UNDEFINED
      )
      check(verifiedOrientation == resolvedOrientation) {
        "Could not verify saved JPEG EXIF orientation"
      }
      promise.resolve(resolvedOrientation)
    } catch (error: Exception) {
      promise.reject("E_EXIF_ORIENTATION", error.message, error)
    }
  }

  override fun persistFile(uri: String, promise: Promise) {
    try {
      val source = File(uri.removePrefix("file://"))
      if (!source.exists()) throw IllegalArgumentException("Source image does not exist: $uri")
      val directory = File(reactApplicationContext.filesDir, "ir-sdk-uploads")
      if (!directory.exists() && !directory.mkdirs()) {
        throw IllegalStateException("Could not create persistent upload directory")
      }
      val extension = source.extension.ifBlank { "jpg" }
      val destination = File(directory, "${UUID.randomUUID()}.$extension")
      source.copyTo(destination, overwrite = false)
      promise.resolve("file://${destination.absolutePath}")
    } catch (error: Exception) {
      promise.reject("E_PERSIST_FILE", error.message, error)
    }
  }

  override fun deleteFile(uri: String, promise: Promise) {
    try {
      val file = File(uri.removePrefix("file://"))
      val uploadDirectory = File(reactApplicationContext.filesDir, "ir-sdk-uploads")
      val isOwnedFile = file.canonicalPath.startsWith(uploadDirectory.canonicalPath + File.separator)
      promise.resolve(isOwnedFile && (!file.exists() || file.delete()))
    } catch (error: Exception) {
      promise.reject("E_DELETE_FILE", error.message, error)
    }
  }

  override fun detectShelf(uri: String, promise: Promise) {
    try {
      val path = uri.removePrefix("file://")
      val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
      BitmapFactory.decodeFile(path, bounds)
      if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
        throw IllegalArgumentException("Unable to read image for shelf detection")
      }

      var sampleSize = 1
      while (bounds.outWidth / sampleSize > 640 || bounds.outHeight / sampleSize > 640) {
        sampleSize *= 2
      }
      val bitmap = BitmapFactory.decodeFile(
        path,
        BitmapFactory.Options().apply { inSampleSize = sampleSize }
      ) ?: throw IllegalArgumentException("Unable to decode image for shelf detection")

      val width = bitmap.width
      val height = bitmap.height
      val pixels = IntArray(width * height)
      bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
      bitmap.recycle()

      fun luminance(pixel: Int): Int {
        val red = pixel shr 16 and 0xff
        val green = pixel shr 8 and 0xff
        val blue = pixel and 0xff
        return (red * 30 + green * 59 + blue * 11) / 100
      }

      val columnEdges = DoubleArray(width)
      val rowEdges = DoubleArray(height)
      var edgeTotal = 0.0
      var edgeSamples = 0
      for (y in 2 until height - 2 step 2) {
        for (x in 2 until width - 2 step 2) {
          val horizontal = kotlin.math.abs(
            luminance(pixels[y * width + x + 1]) -
              luminance(pixels[y * width + x - 1])
          )
          val vertical = kotlin.math.abs(
            luminance(pixels[(y + 1) * width + x]) -
              luminance(pixels[(y - 1) * width + x])
          )
          columnEdges[x] += horizontal.toDouble()
          rowEdges[y] += vertical.toDouble()
          edgeTotal += horizontal + vertical
          edgeSamples += 1
        }
      }

      fun strongest(values: DoubleArray, startRatio: Double, endRatio: Double): Int {
        val start = (values.size * startRatio).toInt().coerceIn(0, values.lastIndex)
        val end = (values.size * endRatio).toInt().coerceIn(start, values.lastIndex)
        var selected = start
        for (index in start..end) {
          if (values[index] > values[selected]) selected = index
        }
        return selected
      }

      val left = strongest(columnEdges, 0.03, 0.45)
      val right = strongest(columnEdges, 0.55, 0.97)
      val top = strongest(rowEdges, 0.03, 0.4)
      val bottom = strongest(rowEdges, 0.6, 0.97)
      val detectedWidthRatio = (right - left).toDouble() / width
      val detectedHeightRatio = (bottom - top).toDouble() / height
      val detectionIsUsable = detectedWidthRatio >= 0.3 &&
        detectedHeightRatio >= 0.35 &&
        detectedWidthRatio * detectedHeightRatio >= 0.18
      val averageEdge = if (edgeSamples > 0) edgeTotal / edgeSamples else 0.0
      val boundaryEdge = (
        columnEdges[left] / (height / 2.0).coerceAtLeast(1.0) +
          columnEdges[right] / (height / 2.0).coerceAtLeast(1.0) +
          rowEdges[top] / (width / 2.0).coerceAtLeast(1.0) +
          rowEdges[bottom] / (width / 2.0).coerceAtLeast(1.0)
        ) / 4.0
      val confidence = if (averageEdge > 0 && detectionIsUsable) {
        (boundaryEdge / (averageEdge * 2.5)).coerceIn(0.0, 1.0)
      } else 0.0

      val safeLeft = if (detectionIsUsable) left else (width * 0.05).toInt()
      val safeRight = if (detectionIsUsable) right else (width * 0.95).toInt()
      val safeTop = if (detectionIsUsable) top else (height * 0.05).toInt()
      val safeBottom = if (detectionIsUsable) bottom else (height * 0.95).toInt()

      fun point(x: Int, y: Int) = Arguments.createMap().apply {
        putDouble("x", x.toDouble() / width * 100.0)
        putDouble("y", y.toDouble() / height * 100.0)
      }
      val points = Arguments.createArray().apply {
        pushMap(point(safeLeft, safeTop))
        pushMap(point(safeRight, safeTop))
        pushMap(point(safeRight, safeBottom))
        pushMap(point(safeLeft, safeBottom))
      }
      promise.resolve(Arguments.createMap().apply {
        putArray("points", points)
        putDouble("confidence", confidence)
      })
    } catch (error: Exception) {
      promise.reject("E_SHELF_DETECTION", error.message, error)
    }
  }

  override fun analyzeBlur(uri: String, promise: Promise) {
    try {
      val path = uri.removePrefix("file://")
      val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
      BitmapFactory.decodeFile(path, bounds)
      var sampleSize = 1
      while (bounds.outWidth / sampleSize > 800 || bounds.outHeight / sampleSize > 800) {
        sampleSize *= 2
      }
      val bitmap = BitmapFactory.decodeFile(
        path,
        BitmapFactory.Options().apply { inSampleSize = sampleSize }
      ) ?: throw IllegalArgumentException("Unable to decode image for blur analysis")
      val width = bitmap.width
      val height = bitmap.height
      val pixels = IntArray(width * height)
      bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
      bitmap.recycle()
      fun gray(pixel: Int): Double {
        val red = pixel shr 16 and 0xff
        val green = pixel shr 8 and 0xff
        val blue = pixel and 0xff
        return (red * 30 + green * 59 + blue * 11) / 100.0
      }
      var count = 0
      var sum = 0.0
      var sumSquares = 0.0
      for (y in 1 until height - 1 step 2) {
        for (x in 1 until width - 1 step 2) {
          val center = gray(pixels[y * width + x])
          val laplacian = gray(pixels[(y - 1) * width + x]) +
            gray(pixels[(y + 1) * width + x]) +
            gray(pixels[y * width + x - 1]) +
            gray(pixels[y * width + x + 1]) - 4.0 * center
          sum += laplacian
          sumSquares += laplacian * laplacian
          count += 1
        }
      }
      val mean = if (count > 0) sum / count else 0.0
      val variance = if (count > 0) sumSquares / count - mean * mean else 0.0
      val threshold = 85.0
      promise.resolve(Arguments.createMap().apply {
        putDouble("variance", variance)
        putDouble("threshold", threshold)
        putBoolean("isBlurry", variance < threshold)
      })
    } catch (error: Exception) {
      promise.reject("E_BLUR_ANALYSIS", error.message, error)
    }
  }

  private fun writeUprightExif(file: File) {
    ExifInterface(file.absolutePath).apply {
      setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
      saveAttributes()
    }
  }

  override fun cropImage(
    uri: String,
    x: Double,
    y: Double,
    width: Double,
    height: Double,
    promise: Promise
  ) {
    try {
      val source = decodeOrientedBitmap(uri.removePrefix("file://"))
      val left = (x.coerceIn(0.0, 1.0) * source.width).toInt()
      val top = (y.coerceIn(0.0, 1.0) * source.height).toInt()
      val cropWidth = (width.coerceIn(0.01, 1.0) * source.width).toInt()
        .coerceAtMost(source.width - left)
      val cropHeight = (height.coerceIn(0.01, 1.0) * source.height).toInt()
        .coerceAtMost(source.height - top)
      val cropped = Bitmap.createBitmap(source, left, top, cropWidth, cropHeight)
      val output = File(reactApplicationContext.cacheDir, "ir-crop-${UUID.randomUUID()}.jpg")
      FileOutputStream(output).use { stream ->
        cropped.compress(Bitmap.CompressFormat.JPEG, 100, stream)
      }
      if (cropped !== source) cropped.recycle()
      source.recycle()
      writeUprightExif(output)
      promise.resolve("file://${output.absolutePath}")
    } catch (error: Exception) {
      promise.reject("E_IMAGE_CROP", error.message, error)
    }
  }

  override fun savePanorama(uri: String, promise: Promise) {
    panoramaExecutor.execute {
      try {
        val context = reactApplicationContext
        val source = File(uri.removePrefix("file://")).canonicalFile
        require(source.parentFile == context.cacheDir.canonicalFile &&
          source.name.startsWith("ir-stitched-") && source.extension == "jpg" && source.isFile) {
          "The panorama is no longer available. Generate the preview again."
        }
        val fileName = "Shelf-panorama-${UUID.randomUUID()}.jpg"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
          val resolver = context.contentResolver
          val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/Performics")
            put(MediaStore.Images.Media.IS_PENDING, 1)
          }
          val target = checkNotNull(resolver.insert(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values
          )) { "Could not create the panorama file." }
          try {
            checkNotNull(resolver.openOutputStream(target)).use { output ->
              source.inputStream().use { it.copyTo(output) }
            }
            val published = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
            check(resolver.update(target, published, null, null) == 1) {
              "Could not publish the panorama file."
            }
          } catch (error: Exception) {
            resolver.delete(target, null, null)
            throw error
          }
        } else {
          val folder = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "Performics")
          check(folder.isDirectory || folder.mkdirs()) { "Could not create the Performics album." }
          val target = File(folder, fileName)
          try {
            source.copyTo(target)
          } catch (error: Exception) {
            target.delete()
            throw error
          }
          MediaScannerConnection.scanFile(context, arrayOf(target.absolutePath), arrayOf("image/jpeg"), null)
        }
        promise.resolve("Pictures/Performics")
      } catch (error: Exception) {
        promise.reject("E_SAVE_PANORAMA", error.message, error)
      }
    }
  }

  override fun shareCameraLogs(report: String, promise: Promise) {
    try {
      val context = reactApplicationContext
      val cache = File(context.cacheDir, "ir-sdk-camera-logs")
      val cutoff = System.currentTimeMillis() - 24 * 60 * 60 * 1000L
      cache.listFiles()?.filter { it.lastModified() < cutoff }?.forEach { it.deleteRecursively() }
      val folder = File(cache, UUID.randomUUID().toString())
      check(folder.mkdirs()) { "Could not prepare camera logs." }
      val file = File(folder, "logs.txt")
      file.writeText(report)
      val uri = FileProvider.getUriForFile(context, "${context.packageName}.irsdk.camera-logs", file)
      val send = Intent(Intent.ACTION_SEND).apply {
        type = "text/plain"
        putExtra(Intent.EXTRA_STREAM, uri)
        clipData = ClipData.newUri(context.contentResolver, file.name, uri)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
      }
      com.facebook.react.bridge.UiThreadUtil.runOnUiThread {
        try {
          val chooser = Intent.createChooser(send, "Share camera logs").apply {
            clipData = send.clipData
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
          }
          val activity = context.currentActivity
          if (activity != null && !activity.isFinishing && !activity.isDestroyed) {
            activity.startActivity(chooser)
          } else {
            chooser.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(chooser)
          }
          promise.resolve(null)
        } catch (error: Exception) {
          promise.reject("E_SHARE_CAMERA_LOGS", error.message, error)
        }
      }
    } catch (error: Exception) {
      promise.reject("E_SHARE_CAMERA_LOGS", error.message, error)
    }
  }

  override fun checkShelfOverlap(
    referenceUri: String, imageUri: String, direction: String,
    minimumOverlap: Double, usePreviewResolution: Boolean, allowFullPointRetry: Boolean, promise: Promise
  ) {
    checkShelfOverlapInternal(referenceUri, imageUri, direction, minimumOverlap, usePreviewResolution,
      allowFullPointRetry, 0.0, promise)
  }

  override fun checkSavedShelfOverlap(
    referenceUri: String, imageUri: String, direction: String,
    minimumOverlap: Double, usePreviewResolution: Boolean, previewAspect: Double, promise: Promise
  ) {
    checkShelfOverlapInternal(referenceUri, imageUri, direction, minimumOverlap, usePreviewResolution,
      true, previewAspect, promise)
  }

  override fun checkLiveShelfPixels(
    referenceUri: String, direction: String, minimumOverlap: Double, pixels: String,
    width: Double, height: Double, stronger: Boolean, promise: Promise
  ) {
    checkShelfOverlapInternal(referenceUri, "", direction, minimumOverlap, true, false, 0.0,
      promise, stronger) {
      require(width.isFinite() && height.isFinite() && width in 1.0..800.0 && height in 1.0..800.0 &&
        width == width.toInt().toDouble() && height == height.toInt().toDouble()) { "Invalid preview size" }
      val count = width.toInt() * height.toInt()
      require(pixels.length == (count + 2) / 3 * 4) { "Invalid preview payload" }
      val gray = android.util.Base64.decode(pixels, android.util.Base64.NO_WRAP)
      require(gray.size == count) { "Invalid preview pixel count" }
      val colors = IntArray(count) { index -> (gray[index].toInt() and 255) * 0x010101 or (0xff shl 24) }
      val bitmap = Bitmap.createBitmap(colors, width.toInt(), height.toInt(), Bitmap.Config.ARGB_8888)
      val scale = 800.0 / maxOf(width, height)
      val scaled = Bitmap.createScaledBitmap(bitmap,
        kotlin.math.round(width * scale).toInt().coerceAtLeast(1),
        kotlin.math.round(height * scale).toInt().coerceAtLeast(1), true)
      if (scaled !== bitmap) bitmap.recycle()
      scaled
    }
  }

  private fun checkShelfOverlapInternal(
    referenceUri: String, imageUri: String, direction: String, minimumOverlap: Double,
    usePreviewResolution: Boolean, saved: Boolean, previewAspect: Double, promise: Promise,
    stronger: Boolean = false, liveBitmap: (() -> Bitmap)? = null
  ) {
    val generation = if (saved) overlapGeneration.incrementAndGet() else overlapGeneration.get()
    val queuedAt = android.os.SystemClock.elapsedRealtime()
    overlapExecutor.execute {
      val startedAt = android.os.SystemClock.elapsedRealtime()
      try {
        if (!saved && generation != overlapGeneration.get()) {
          promise.resolve(Arguments.createMap().apply {
            putBoolean("matches", false)
            putDouble("overlapPercent", 0.0)
            putDouble("drift", 0.0)
            putArray("diagnostics", Arguments.createArray().apply { pushString("Skipped pending live check for saved photo") })
          })
          return@execute
        }
        ensureShelfVisionReady()
        val maxSize = if (usePreviewResolution) 800 else 1200
        val diagnostics = mutableListOf<String>()
        fun check(aspect: Double, retry: Boolean) = ShelfPanorama.checkPair(
          reactApplicationContext, referenceUri, direction, minimumOverlap, maxSize, retry, !saved, diagnostics::add, stronger
        ) { reference ->
          if (!reference && liveBitmap != null) return@checkPair liveBitmap()
          val uri = if (reference) referenceUri else imageUri
          val bitmap = decodeOrientedBitmap(uri.removePrefix("file://"), maxSize)
          if (reference || aspect <= 0.0) bitmap else centerCropForOverlap(bitmap, aspect)
        }
        val framed = if (saved && usePreviewResolution && previewAspect.isFinite() && previewAspect > 0.0) {
          diagnostics.add("Saved photo: matching live center framing aspect=$previewAspect")
          check(previewAspect, false)
        } else null
        val overlap = framed ?: check(0.0, saved)
        if (overlap != null && saved && framed == null) synchronized(captureReferences) {
          val imagePath = imageUri.removePrefix("file://")
          captureReferences.remove(imagePath)
          captureReferences[imagePath] = CaptureReference(
            stitchInput(imagePath), stitchInput(referenceUri.removePrefix("file://")), direction, maxSize, overlap
          )
          if (captureReferences.size > 128) captureReferences.remove(captureReferences.keys.first())
        }
        promise.resolve(Arguments.createMap().apply {
          putBoolean("matches", overlap != null)
          putDouble("overlapPercent", overlap?.percent ?: 0.0)
          putDouble("drift", overlap?.drift ?: 0.0)
          putDouble("nativeQueueMs", (startedAt - queuedAt).toDouble())
          putDouble("nativeWorkMs", (android.os.SystemClock.elapsedRealtime() - startedAt).toDouble())
          putArray("diagnostics", Arguments.createArray().apply { diagnostics.forEach { pushString(it) } })
        })
      } catch (error: Exception) {
        promise.reject("E_SHELF_OVERLAP", error.message, error)
      } catch (error: LinkageError) {
        promise.reject("E_SHELF_OVERLAP", "Could not load shelf alignment.", error)
      }
    }
  }

  private fun centerCropForOverlap(bitmap: Bitmap, aspect: Double): Bitmap {
    val width = minOf(bitmap.width, kotlin.math.round(bitmap.height * aspect).toInt()).coerceAtLeast(1)
    val height = minOf(bitmap.height, kotlin.math.round(bitmap.width / aspect).toInt()).coerceAtLeast(1)
    val cropped = Bitmap.createBitmap(bitmap, (bitmap.width - width) / 2, (bitmap.height - height) / 2, width, height)
    if (cropped !== bitmap) bitmap.recycle()
    return cropped
  }

  override fun stitchImages(
    uris: com.facebook.react.bridge.ReadableArray, minOverlapPercent: Double, promise: Promise
  ) = stitchImagesInternal(uris, minOverlapPercent, null, promise)

  override fun stitchImagesWithOrientation(
    uris: com.facebook.react.bridge.ReadableArray, minOverlapPercent: Double, orientation: String, promise: Promise
  ) = stitchImagesInternal(uris, minOverlapPercent, orientation, promise)

  private fun stitchImagesInternal(
    uris: com.facebook.react.bridge.ReadableArray, minOverlapPercent: Double, orientation: String?, promise: Promise
  ) {
    try {
      val paths = (0 until uris.size()).map { index ->
        uris.getString(index)?.removePrefix("file://")
          ?: throw IllegalArgumentException("Image ${index + 1} has no URI")
      }
      require(paths.isNotEmpty()) { "At least one image is required" }
      panoramaExecutor.execute {
        try {
          val minimumOverlap = minOverlapPercent.coerceIn(10.0, 70.0)
          val inputs = paths.map(::stitchInput)
          cachedPanorama?.takeIf {
            it.inputs == inputs && it.minimumOverlap == minimumOverlap &&
              it.orientation == orientation && it.file.length() > 0
          }?.let {
            android.util.Log.d("IRShelfPanorama", "Reusing panorama for ${paths.size} photos")
            resolvePanorama(it, promise)
            return@execute
          }
          ensureShelfVisionReady()
          val indices = paths.withIndex().associate { it.value to it.index }
          val overrides = paths.map { path ->
            if (orientation == null) return@map null
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(path, bounds)
            val tag = readExifOrientation(path)
            val resolved = resolveOrientation(tag, bounds.outWidth, bounds.outHeight, orientation == "landscape")
            resolved.takeIf { it != tag }
          }
          val hints = synchronized(captureReferences) {
            paths.mapIndexedNotNull { index, path ->
              val reference = captureReferences[path] ?: return@mapIndexedNotNull null
              val previous = indices[reference.target.path] ?: return@mapIndexedNotNull null
              if (inputs[index] != reference.source || inputs[previous] != reference.target ||
                overrides[index] != null || overrides[previous] != null) return@mapIndexedNotNull null
              index to ShelfPanorama.CaptureHint(previous, reference.direction, reference.scale, reference.overlap)
            }.toMap()
          }
          val result = try {
            ShelfPanorama.stitch(reactApplicationContext, paths.size, minimumOverlap, hints = hints) {
              decodeOrientedBitmap(paths[it], 1200, overrides[it])
            }
          } catch (_: ShelfPanorama.InsufficientOverlap) {
            // Retry at the same feature scale used by live overlap validation.
            ShelfPanorama.stitch(reactApplicationContext, paths.size, minimumOverlap, maxSize = 800, hints = hints) {
              decodeOrientedBitmap(paths[it], 800, overrides[it])
            }
          }
          val outputDir = File(reactApplicationContext.cacheDir, "ir-panoramas")
          val outputFile = File(outputDir, "ir-stitched-${UUID.randomUUID()}.jpg")
          try {
            check(outputDir.isDirectory || outputDir.mkdirs()) { "Could not prepare the panorama cache." }
            val cutoff = System.currentTimeMillis() - 24 * 60 * 60 * 1000L
            outputDir.listFiles()?.forEach { file ->
              if (file.isFile && file.lastModified() < cutoff) file.delete()
            }
            FileOutputStream(outputFile).use { stream ->
              check(result.bitmap.compress(Bitmap.CompressFormat.JPEG, 92, stream)) {
                "Could not save the shelf panorama."
              }
            }
            writeUprightExif(outputFile)
          } catch (error: Exception) {
            outputFile.delete()
            throw error
          } finally {
            result.bitmap.recycle()
          }

          val panorama = CachedPanorama(inputs, minimumOverlap, orientation, outputFile, result.matches)
          cachedPanorama = panorama
          resolvePanorama(panorama, promise)
        } catch (error: Exception) {
          promise.reject("E_IMAGE_STITCH", error.message, error)
        } catch (error: LinkageError) {
          promise.reject("E_IMAGE_STITCH", "Could not load the shelf stitching library.", error)
        }
      }
    } catch (error: Exception) {
      promise.reject("E_IMAGE_STITCH", error.message, error)
    }
  }

  private fun resolvePanorama(panorama: CachedPanorama, promise: Promise) {
    val overlapResults = Arguments.createArray()
    panorama.matches.forEach { match ->
      overlapResults.pushMap(Arguments.createMap().apply {
        putInt("first", match.first)
        putInt("second", match.second)
        putDouble("overlapPercent", match.overlap)
        putDouble("confidence", match.confidence)
      })
    }
    promise.resolve(Arguments.createMap().apply {
      putString("combinedImagePath", "file://${panorama.file.absolutePath}")
      putArray("overlapResults", overlapResults)
    })
  }

  private fun ensureShelfVisionReady() {
    val delivery = try {
      Class.forName("com.performics.ShelfVisionDelivery")
    } catch (_: ClassNotFoundException) { return }
    try {
      delivery.getMethod("ensureReady", android.content.Context::class.java, android.app.Activity::class.java)
        .invoke(null, reactApplicationContext, reactApplicationContext.currentActivity)
    } catch (error: java.lang.reflect.InvocationTargetException) {
      throw IllegalStateException(error.targetException.message ?: "Could not prepare image processing.", error.targetException)
    }
  }

  companion object {
    private val overlapExecutor = Executors.newSingleThreadExecutor()
    private val panoramaExecutor = Executors.newSingleThreadExecutor()
    const val NAME = NativeIrSdkSpec.NAME
  }
}
