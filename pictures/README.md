# The pictures

This program reads the pixels of the images in requests. The engine has one thread, and reading an image can take
seconds, so it is a process of its own. The engine starts it and talks to it through two pipes. It decides nothing: the
package `images` says how large an image is and how many patches it gets, and this program makes these patches.

It takes the place of `front/img/decode.c`, of the parts of `front/img/vendor/stb_image.h` that this uses, and of the
second half of `front/src/vision.rs`. The pixels are the same bytes, and the patches the same bits. It has no `unsafe`
code and uses no other crates.

| File | What |
|---|---|
| `main.rs`, `pipe.rs` | the pipes, the requests and the answers |
| `prepare.rs` | from a request to its patches |
| `decode.rs`, `budget.rs`, `bytes.rs` | which format it is, and the limits |
| `png.rs`, `inflate.rs` | PNG |
| `jpeg.rs`, `huffman.rs`, `scan.rs`, `transform.rs`, `widen.rs` | JPEG |
| `resize.rs`, `patches.rs` | the size that the model wants, and the numbers that it reads |

## The pipes

Requests come in on the standard input, and answers go out on the standard output. All numbers are words of 32 bits, the
low byte first. A message is its kind, how many words follow, and these words. Each request gets one answer, in the same
order. The program ends when the input does.

There is one kind of request, 1:

| Word | What |
|---|---|
| 0, 1 | the width and the height of the image, in pixels |
| 2, 3 | the rows and the columns of patches |
| 4 | how many bytes the file has |
| from 5 on | the file, with zeros up to a whole word |

The answer is one of these:

| Kind | Words |
|---|---|
| 0, done | 588 for each patch: the bits of an `f32` |
| 1, refused | one: the reason |

The patches come row by row. Each has 14 times 14 numbers for red, then for green, then for blue, from -1 to 1.

| Reason | What | The original says |
|---|---|---|
| 1 | there are no bytes | `empty image data` |
| 2 | more than 18 MiB | `image payload too large` |
| 3 | neither a PNG nor a JPEG | `image bytes are neither valid PNG nor valid JPEG` |
| 4 | what comes before the pixels is wrong | `failed to parse PNG/JPEG header` |
| 5 | a side over 16384 pixels, or over 32 million pixels | `image dimension ... exceeds max`, `image pixel count ...` |
| 6 | another size than words 0 and 1 say | `image grid changed between decodes` |
| 7 | the pixels are damaged, or need too much memory | `failed to decode PNG/JPEG pixel data ...` |
| 8 | there can't be such a request | |

Reason 8 is for a grid that has no patches, more than 3072 in a line or more than 16384 in all, for words that aren't 0
after the file, and for a grid whose shape has nothing to do with the image's. The plan of `images` never gives these.

If a message can't be a request at all, the program writes why to the standard error and ends with the status 1, since
nobody knows where the next message would begin.

## Memory and time

An image gets the 192 MiB that the original gives it, counted in the same way: each buffer of the original counts, also
where this program has none, and nothing is ever given back. So both refuse the same images for that. The file comes on
top, and what is made from the pixels later takes less. So the program never has more than about 220 MiB.

Every loop ends with the file, with the pixels, or after 500 scans. So the time depends on the limits only.
`python3 tests/pictures_slow.py target/release/pictures` measures the files that take the longest: 9 to 14 seconds
for a JPEG of 32 million pixels in 500 scans, on a busy machine. The engine should still have a limit of its own, and
end the process after that. It can start another one at once, since nothing is kept from one request to the next.

## Checks

`cargo test` has small ones. The comparison with the original is

```
tests/pictures_diff.sh DS41/front diff SEED COUNT
```

It makes images with every kind of color, depth, filter, interlacing, block and code that the two formats have, and
JPEGs with every subsampling, restarts, and scans in any order. Half of them are damaged or cut. The original's own code
reads each of them too. Both must give the same pixels, or refuse the image at the same point.
