<template>
  <div>
    <video ref="video" autoplay playsinline style="display:none;"></video>
    <canvas ref="canvas" :width="w" :height="h"></canvas>
    <div>
      <button @click="start">Start</button>
      <button @click="stop">Stop</button>
      <p>Detected word: {{ word }}</p>
      <p v-if="status">Status: {{ status }}</p>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'

const w = 320
const h = 320
const video = ref(null)
const canvas = ref(null)
let stream = null
let running = false
let timer = null

const apiUrl = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const buffer = []
const word = ref("")
const status = ref('')

async function start(){
  if (running) return
  running = true
  status.value = 'Requesting camera...'
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){
    status.value = 'getUserMedia not supported in this browser'
    running = false
    return
  }

  try {
    const devs = await navigator.mediaDevices.enumerateDevices()
    console.log('media devices:', devs)

    // try a flexible constraint first (use ideal rather than exact)
    const primaryConstraints = { video: { width: { ideal: w }, height: { ideal: h } }, audio: false }
    try {
      stream = await navigator.mediaDevices.getUserMedia(primaryConstraints)
    } catch (err) {
      console.warn('primary getUserMedia failed', err)
      // if no device matches, try a permissive fallback
      if (err && (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError')){
        try {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        } catch (err2) {
          console.error('fallback getUserMedia failed', err2)
          status.value = `Camera error: ${err2.name || err2}`
          running = false
          return
        }
      } else {
        status.value = `Camera error: ${err.name || err}`
        running = false
        return
      }
    }

    video.value.srcObject = stream
    // some browsers require play() to be awaited
    await video.value.play().catch(()=>{})
    status.value = ''
    tick()
  } catch (err) {
    console.error('start() error', err)
    status.value = `Camera startup failed: ${err.name || err}`
    running = false
  }
}

function stop(){
  running = false
  if (stream) {
    stream.getTracks().forEach(t => t.stop())
    stream = null
  }
  if (timer) clearTimeout(timer)
  status.value = ''
}

async function tick(){
  if (!running) return
  const ctx = canvas.value.getContext('2d')
  ctx.drawImage(video.value, 0, 0, w, h)
  canvas.value.toBlob(async (blob) => {
    if (!blob) { schedule(); return }
    const fd = new FormData()
    fd.append('file', blob, 'frame.jpg')
    try {
      const res = await fetch(`${apiUrl}/predict`, { method:'POST', body: fd })
      if (res.ok){
        const data = await res.json()
        const preds = data.predictions || []
        if (preds.length){
          // pick highest score
          preds.sort((a,b)=>b.score - a.score)
          const top = preds[0]
          const label = top.label
          if (label === 'stop') {
            // form word from buffer
            const formed = formWord(buffer)
            word.value = formed
            buffer.length = 0
            stop()
            return
          }
          if (label !== 'space' && label !== 'joint') {
            // push label with simple de-dup
            if (buffer.length === 0 || buffer[buffer.length-1] !== label){
              buffer.push(label)
            }
          }
        }
      }
    } catch (err) {
      console.error('err', err)
    } finally {
      schedule()
    }
  }, 'image/jpeg', 0.6)
}

function schedule(){
  timer = setTimeout(tick, 300) // ~3 FPS; tune slower if needed
}

function formWord(arr){
  // remove duplicates in a run and join
  if (!arr.length) return ''
  const out = [arr[0]]
  for (let i=1;i<arr.length;i++){
    if (arr[i] !== arr[i-1]) out.push(arr[i])
  }
  return out.join('')
}
</script>
