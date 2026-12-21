'use client'

import { useEffect, useRef } from 'react'
import { marked } from 'marked'
import katex from 'katex'
import hljs from 'highlight.js/lib/core'
import javascript from 'highlight.js/lib/languages/javascript'
import python from 'highlight.js/lib/languages/python'
import bash from 'highlight.js/lib/languages/bash'
import 'highlight.js/styles/github.min.css'
import 'katex/dist/katex.min.css'

// Register languages
hljs.registerLanguage('javascript', javascript)
hljs.registerLanguage('python', python)
hljs.registerLanguage('bash', bash)

interface Source {
  title: string
  pdf_url?: string | null
  acm_url?: string | null
  abstract_url?: string | null
}

interface AnswerSectionProps {
  answer: string
  sources?: Source[]
  processingTime?: number
  isVisible: boolean
}

interface MathItem {
  tex: string
  display: boolean
}

// Private-use characters mark where a formula goes back in after markdown rendering.
const MATH_OPEN = '\uE000'
const MATH_CLOSE = '\uE001'

const escapeHtml = (text: string) =>
  text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')

const escapeMarkdown = (text: string) => text.replace(/([\\`*_{}[\]<>~|])/g, '\\$1')

// The answer is model output built from scraped paper text, so raw HTML is
// shown as text, images are not loaded and only web links are followed.
const renderer = new marked.Renderer()
renderer.html = (html: string) => escapeHtml(html)
renderer.image = (_href: string, _title: string | null, text: string) => escapeHtml(text)
renderer.link = (href: string, _title: string | null | undefined, text: string) => {
  if (!/^https?:\/\//i.test(href)) return text
  const isCitation = text.startsWith('[') && text.endsWith(']')
  return `<a href="${encodeURI(href).replace(/%25/g, '%')}"${
    isCitation ? ' class="citation"' : ''
  } target="_blank" rel="noopener noreferrer">${text}</a>`
}

/** Replace LaTeX formulas with placeholders so markdown does not alter them. */
function extractMath(text: string, store: MathItem[]): string {
  const stash = (tex: string, display: boolean) => {
    store.push({ tex: tex.trim(), display })
    return `${MATH_OPEN}${store.length - 1}${MATH_CLOSE}`
  }

  return text
    .replace(/\$\$([\s\S]+?)\$\$/g, (_match, tex: string) => stash(tex, true))
    .replace(/\\\[([\s\S]+?)\\\]/g, (_match, tex: string) => stash(tex, true))
    .replace(/\\\(([\s\S]+?)\\\)/g, (_match, tex: string) => stash(tex, false))
    // $...$ with no space inside the dollars and no digit after the closing
    // one, so that prices such as "$5 and $10" are left alone.
    .replace(
      /(^|[^\\$\w])\$(?!\s)([^$\n]*?[^\s\\$])\$(?![\d$])/g,
      (_match, before: string, tex: string) => before + stash(tex, false)
    )
}

function findSource(citation: string, sources: Source[]): Source | undefined {
  const wanted = citation.trim().toLowerCase()
  const exact = sources.find((s) => s.title.toLowerCase() === wanted)
  if (exact || wanted.length < 12) return exact
  return sources.find((s) => {
    const title = s.title.toLowerCase()
    return title.includes(wanted) || wanted.includes(title)
  })
}

/** Turn [Paper Title] citations into links to the paper. */
function linkCitations(text: string, sources: Source[]): string {
  if (sources.length === 0) return text

  return text.replace(/\[([^[\]\n]+)\](?!\()/g, (match, label: string) => {
    const source = findSource(label, sources)
    const url = source?.pdf_url || source?.abstract_url || source?.acm_url
    if (!url || /[<>\s]/.test(url)) return match
    return `[\\[${escapeMarkdown(label)}\\]](<${url}>)`
  })
}

function renderAnswer(answer: string, sources: Source[]): string {
  const math: MathItem[] = []

  // Code spans and fenced blocks (odd indexes after the split) are left untouched.
  const prepared = answer
    .split(/(```[\s\S]*?```|`[^`\n]+`)/g)
    .map((part, index) => (index % 2 === 1 ? part : linkCitations(extractMath(part, math), sources)))
    .join('')

  const html = marked.parse(prepared, { renderer, gfm: true, async: false }) as string

  return html.replace(new RegExp(`${MATH_OPEN}(\\d+)${MATH_CLOSE}`, 'g'), (_match, index: string) => {
    const item = math[Number(index)]
    try {
      return katex.renderToString(item.tex, { displayMode: item.display, throwOnError: false })
    } catch {
      return escapeHtml(item.tex)
    }
  })
}

export function AnswerSection({ answer, sources = [], processingTime, isVisible }: AnswerSectionProps) {
  const contentRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const content = contentRef.current
    if (!content || !answer) return

    try {
      content.innerHTML = renderAnswer(answer, sources)
      content.querySelectorAll('pre code').forEach((block) => {
        hljs.highlightElement(block as HTMLElement)
      })
    } catch (error) {
      console.error('Error parsing markdown:', error)
      content.textContent = answer
    }
  }, [answer, sources])

  if (!isVisible) return null

  return (
    <div className="bg-white rounded-2xl border border-gray-200 shadow-sm overflow-hidden">
      <div className="px-6 md:px-8 py-5 border-b border-gray-100 bg-gradient-to-r from-gray-50 to-white">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-2 h-2 bg-blue-600 rounded-full"></div>
            <h3 className="text-lg md:text-xl font-semibold text-gray-900">Answer</h3>
          </div>
          {processingTime && (
            <span className="text-xs md:text-sm text-gray-500 bg-gray-100 px-3 py-1 rounded-full font-medium">
              {processingTime.toFixed(1)}s
            </span>
          )}
        </div>
      </div>
      <div className="px-6 md:px-8 py-6 md:py-8">
        <div ref={contentRef} className="prose answer-content max-w-none" />
      </div>
    </div>
  )
}
