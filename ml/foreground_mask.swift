// swiftc -O ml/foreground_mask.swift -o ml/.masks/fg && ml/.masks/fg OUT_DIR IMAGE...
// แยกวัตถุเด่นออกจากฉากหลังด้วย macOS Vision -> OUT_DIR/<คลาส>/<ชื่อไฟล์>.png (ขาว = วัตถุ) ภาพที่หาไม่เจอจะไม่มีไฟล์
import AppKit
import CoreImage
import Vision
let a = CommandLine.arguments, ctx = CIContext()
for p in a.dropFirst(2) {
    autoreleasepool {
        let u = URL(fileURLWithPath: p), d = URL(fileURLWithPath: a[1]).appendingPathComponent(u.deletingLastPathComponent().lastPathComponent)
        // ลดภาพและหมุนตาม EXIF ก่อน ให้ตรงกับที่ Python โหลด
        guard let s = CGImageSourceCreateWithURL(u as CFURL, nil),
              let im = CGImageSourceCreateThumbnailAtIndex(s, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: 768] as CFDictionary) else { print("อ่านไม่ได้ \(p)"); return }
        let r = VNGenerateForegroundInstanceMaskRequest(), h = VNImageRequestHandler(cgImage: im)
        do {
            try h.perform([r])
            guard let o = r.results?.first else { return }
            let m = CIImage(cvPixelBuffer: try o.generateScaledMaskForImage(forInstances: o.allInstances, from: h))
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            try ctx.writePNGRepresentation(of: m, to: d.appendingPathComponent(u.lastPathComponent + ".png"), format: .L8, colorSpace: CGColorSpace(name: CGColorSpace.linearGray)!)
        } catch { print("พลาด \(p): \(error)") }
    }
}
