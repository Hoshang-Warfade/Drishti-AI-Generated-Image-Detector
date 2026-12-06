import { useRef, useState } from 'react'

function ImageUpload({
  onChooseFile,
  onFileSelect,
  onFileError
}) {
  const dragCounter = useRef(0)

  const [isDragging, setIsDragging] = useState(false)

  function handleDragEnter(event) {
    event.preventDefault()

    if (!event.dataTransfer.types.includes('Files')) {
      return
    }

    dragCounter.current += 1
    setIsDragging(true)
  }

  function handleDragOver(event) {
    event.preventDefault()

    event.dataTransfer.dropEffect =
      event.dataTransfer.types.includes('Files')
        ? 'copy'
        : 'none'
  }

  function handleDragLeave(event) {
    event.preventDefault()

    dragCounter.current = Math.max(
      0,
      dragCounter.current - 1
    )

    if (dragCounter.current === 0) {
      setIsDragging(false)
    }
  }

  function handleDrop(event) {
    event.preventDefault()

    dragCounter.current = 0
    setIsDragging(false)

    const files = event.dataTransfer.files

    if (files.length === 0) {
      return
    }

    if (files.length > 1) {
      onFileError('Please select only one image at a time.')
      return
    }

    onFileSelect(files[0])
  }

  return (
    <div
      className={`upload-dropzone ${isDragging ? 'is-dragging' : ''}`}
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >

      <div className="upload-icon">
        <span
          className="material-symbols-outlined"
          aria-hidden="true"
        >
          cloud_upload
        </span>
      </div>

      <div className="upload-text">
        <h3>
          {isDragging
            ? 'Release to select image'
            : 'Drop your image here'}
        </h3>

        <p>or choose a file from your device</p>
      </div>

      <button
        type="button"
        className="primary-button"
        onClick={onChooseFile}
      >
        <span
          className="material-symbols-outlined"
          aria-hidden="true"
        >
          add_photo_alternate
        </span>

        Choose Image
      </button>

      <p className="upload-requirements">
        JPEG, PNG, WebP. Maximum 10 MiB.
      </p>

    </div>
  )
}

export default ImageUpload