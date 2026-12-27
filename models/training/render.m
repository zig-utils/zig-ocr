// Offline fixture generation only. Run in the directory made by generate.py.
#import <AppKit/AppKit.h>
#import <CoreText/CoreText.h>

static NSImage *canvas(NSSize size, double stretch, int margin) {
    NSSize pixels = NSMakeSize(ceil(size.width * stretch) + margin, ceil(size.height));
    NSImage *image = [[NSImage alloc] initWithSize:pixels];
    [image lockFocus];
    [NSColor.whiteColor setFill];
    NSRectFill(NSMakeRect(0, 0, pixels.width, pixels.height));
    return image;
}

static NSImage *render(NSString *text, NSFont *font, BOOL syriac, unsigned *seed) {
    NSPoint origin = NSMakePoint(5, 0);
    NSDictionary *attrs = @{NSFontAttributeName:font, NSForegroundColorAttributeName:NSColor.blackColor};
    if (!syriac) {
        NSImage *image = canvas([text sizeWithAttributes:attrs], 1, 10);
        [text drawAtPoint:origin withAttributes:attrs];
        [image unlockFocus];
        return image;
    }

    // Vary width, spacing and ink thickness on the Syriac lines.
    double stretch = 0.92 + 0.025 * (rand_r(seed) % 10);
    double thin = -0.2 + 0.25 * (rand_r(seed) % 10);
    NSMutableAttributedString *line = [[NSMutableAttributedString alloc] initWithString:text
                                                                            attributes:attrs];
    NSRange all = NSMakeRange(0, text.length);
    [line addAttributes:@{NSStrokeWidthAttributeName:@(-0.005),
                          NSStrokeColorAttributeName:NSColor.whiteColor} range:all];
    for (NSUInteger i = 0; i < text.length; ++i) {
        if ([text characterAtIndex:i] == ' ') {
            [line addAttribute:NSKernAttributeName value:@(font.pointSize * 0.045 * (rand_r(seed) % 6))
                         range:NSMakeRange(i, 1)];
        }
    }

    NSImage *image = canvas(line.size, stretch, 12);
    CGContextRef context = NSGraphicsContext.currentContext.CGContext;
    CGContextScaleCTM(context, stretch, 1);
    CGContextSetShouldAntialias(context, false);
    [line drawAtPoint:origin];
    if (thin > 0) {
        // The white outline can cover every pixel center of a small dot.
        // Blend its edge coverage so partial strokes still contribute ink.
        CGContextSetShouldAntialias(context, true);
        [line addAttribute:NSStrokeWidthAttributeName value:@(thin) range:all];
        [line drawAtPoint:origin];
    }
    [image unlockFocus];
    return image;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) {
            fprintf(stderr, "usage: render FILE.tsv\n");
            return 1;
        }
        [NSApplication sharedApplication];
        // Framework calls may consume the process-wide rand() stream.
        // Keep augmentation independent of font registration and drawing.
        unsigned seed = 42;
        for (NSString *file in @[@"fonts/SyrCOMEdessa.otf", @"fonts/SyrCOMTalada.otf"]) {
            NSURL *url = [NSURL fileURLWithPath:file];
            CTFontManagerRegisterFontsForURL((__bridge CFURLRef)url, kCTFontManagerScopeProcess, NULL);
        }
        NSString *path = [NSString stringWithUTF8String:argv[1]];
        NSError *error = nil;
        NSString *input = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
        if (!input) {
            NSLog(@"%@", error);
            return 1;
        }
        for (NSString *row in [input componentsSeparatedByString:@"\n"]) {
            @autoreleasepool {
                if (row.length == 0) continue;
                NSArray<NSString *> *fields = [row componentsSeparatedByString:@"\t"];
                if (fields.count != 4) {
                    NSLog(@"Malformed row %@", row);
                    return 1;
                }
                NSString *name = fields[0], *face = fields[1], *text = fields[3];
                double size = fields[2].doubleValue;
                NSFont *font = [face isEqualToString:@"system"] ? [NSFont systemFontOfSize:size]
                                                                : [NSFont fontWithName:face size:size];
                if (!font) {
                    NSLog(@"Missing font %@", face);
                    return 1;
                }
                NSImage *image = render(text, font, [face hasPrefix:@"Estrangelo"] ||
                                                    [face hasPrefix:@"NotoSansSyriac"], &seed);
                NSBitmapImageRep *rep = [NSBitmapImageRep imageRepWithData:image.TIFFRepresentation];
                NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
                if (![png writeToFile:[name stringByAppendingString:@".png"] options:NSDataWritingAtomic error:&error] ||
                    ![text writeToFile:[name stringByAppendingString:@".gt.txt"] atomically:YES
                              encoding:NSUTF8StringEncoding error:&error]) {
                    NSLog(@"Cannot save %@ (%@)", name, error);
                    return 1;
                }
            }
        }
    }
    return 0;
}
