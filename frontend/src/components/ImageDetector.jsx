import { useRef, useState } from 'react'
import ImageUpload from './ImageUpload'
import ImagePreview from './ImagePreview'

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

  function openFilePicker() {
    fileInputRef.current.click()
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
  }

  function handleFileSelect(file) {
    const validationError = validateFile(file)

    if (validationError) {
      handleFileError(validationError)
      return
    }

    setError(null)
    setSelectedFile(file)
  }

  function handleRemoveFile() {
    setSelectedFile(null)
    setError(null)
    fileInputRef.current.value = ''
  }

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
        <>
          <ImagePreview
            file={selectedFile}
            onReplace={openFilePicker}
            onRemove={handleRemoveFile}
          />

          <div className="detector-actions">
            <p className="upload-requirements">
              JPEG, PNG, WebP. Maximum 10 MiB.
            </p>

            <button
              type="button"
              className="primary-button"
              disabled
            >
              Analyze Image
            </button>
          </div>
        </>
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
            <h3>Unable to select image</h3>
            <p>{error}</p>
          </div>
        </div>
      )}

    </div>
  )
}

export default ImageDetector