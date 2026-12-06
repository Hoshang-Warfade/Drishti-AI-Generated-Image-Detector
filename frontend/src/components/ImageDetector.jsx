import { useRef, useState } from 'react'
import ImageUpload from './ImageUpload'
import ImagePreview from './ImagePreview'
import PredictionResult from './PredictionResult'
import { predictImage } from '../services/api'

const MAX_FILE_SIZE = 10 * 1024 * 1024

const SUPPORTED_TYPES = [
  'image/jpeg',
  'image/png',
  'image/webp'
]

function validateFile(file) {
  if (file.size === 0) {
    return 'The selected image is empty.'
  }

  if (file.size > MAX_FILE_SIZE) {
    return 'Image exceeds the maximum file size of 10 MiB.'
  }

  if (!SUPPORTED_TYPES.includes(file.type)) {
    return 'Unsupported image format. Please select a JPEG, PNG or WebP image.'
  }

  return null
}

function ImageDetector() {
  const fileInputRef = useRef(null)

  const [selectedFile, setSelectedFile] = useState(null)
  const [error, setError] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [isLoading, setIsLoading] = useState(false)

  function openFilePicker() {
    fileInputRef.current.click()
  }
  function handleAnalyzeAnother() {
    handleRemoveFile()

    window.scrollTo({
      top: 0,
      behavior: 'instant'
    })
}

  function handleFileChange(event) {
    const file = event.target.files[0]

    if (file) {
      handleFileSelect(file)
    }

    event.target.value = ''
  }

  function handleFileError(message) {
    setError(message)
    setSelectedFile(null)
    setPrediction(null)
  }

  function handleFileSelect(file) {
    const validationError = validateFile(file)

    if (validationError) {
      handleFileError(validationError)
      return
    }

    setError(null)
    setPrediction(null)
    setSelectedFile(file)
  }

  function handleRemoveFile() {
    setSelectedFile(null)
    setError(null)
    setPrediction(null)

    fileInputRef.current.value = ''
  }

  async function handleAnalyze() {
    if (!selectedFile || isLoading) {
      return
    }

    setError(null)
    setPrediction(null)
    setIsLoading(true)

    try {
      const result = await predictImage(selectedFile)

      setPrediction(result)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'An unexpected error occurred. Please try again.'
      )
    } finally {
      setIsLoading(false)
    }
  }

  const canModifyImage = !isLoading && !prediction

  return (
    <div className="detector-card">

      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        hidden
        onChange={handleFileChange}
      />

      {selectedFile ? (
        <ImagePreview
          file={selectedFile}
          onReplace={
            canModifyImage ? openFilePicker : undefined
          }
          onRemove={
            canModifyImage ? handleRemoveFile : undefined
          }
        />
      ) : (
        <ImageUpload
          onChooseFile={openFilePicker}
          onFileSelect={handleFileSelect}
          onFileError={handleFileError}
        />
      )}

      {error && (
        <div className="error-message" role="alert">
          <span
            className="material-symbols-outlined"
            aria-hidden="true"
          >
            error_outline
          </span>

          <div>
            <h3>
              {selectedFile
                ? 'Unable to analyze image'
                : 'Unable to select image'}
            </h3>

            <p>{error}</p>
          </div>
        </div>
      )}

      {selectedFile && (
        <>
          {isLoading ? (
            <div className="loading-state" role="status">

              <div
                className="loading-spinner"
                aria-hidden="true"
              />

              <h3>Analyzing your image...</h3>

              <p>
                Please wait while the model evaluates your image.
              </p>

            </div>
          ) : prediction ? (
            <PredictionResult
              prediction={prediction}
              onReset={handleAnalyzeAnother}
            />
          ) : (
            <div className="detector-actions">

              <p className="upload-requirements">
                JPEG, PNG, WebP. Maximum 10 MiB.
              </p>

              <button
                type="button"
                className="primary-button"
                onClick={handleAnalyze}
              >
                <span
                  className="material-symbols-outlined"
                  aria-hidden="true"
                >
                  {error ? 'refresh' : 'auto_awesome'}
                </span>

                {error ? 'Retry Analysis' : 'Analyze Image'}
              </button>

            </div>
          )}
        </>
      )}

    </div>
  )
}

export default ImageDetector