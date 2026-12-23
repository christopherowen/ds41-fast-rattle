// The original's reader of images, for `pictures_diff.rs`. DECODE is the path of its `front/img/decode.c`.
// Where it would end the whole process, it only says so here.
int original_failed = 0;
#define STBI_ASSERT(x) ((x) ? (void)0 : (void)(original_failed = 1))
#include DECODE
int original_state_bytes(void) { return (int)sizeof(stbi__jpeg); }
