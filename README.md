# ds41-fast-rattle

A port of [ds41-fast](https://github.com/knapcio/ds41-fast), the C++ and CUDA engine that runs DeepSeek-V4.1-Flash on
four DGX Sparks, to [Rattle](https://github.com/anthropics/rattle). Rattle is a language like Rust in which each
function states what it does, and the build fails unless a proof shows that it does that. It follows ds41-fast
[v0.20.2](docs/port.md#what-v0202-changes) of 27 December 2026.

**It runs on four Sparks at a switch, with the real weights, since 25 December 2026**: chats, completions and
`/v1/responses`, with the engine's drafts. At temperature 0 [it gives the same answers as ds41-fast](#on-four-sparks), and both
have the same numbers after each layer. It was slower than ds41-fast there.

Much has come since, and has only run with stand-ins for the GPUs: pictures, answers that follow a JSON schema, a ring of
cables, branches that try other tokens beside the drafts, drafts from the tables of all requests, orders over the network
cards, threads that read the requests, [several orders in one message](docs/engine.md#several-orders-in-one-message), and all
that came with v0.20: edited copies as drafts, `min_p`, tokens that are drawn again if a schema refuses them, and memory pages that are
sorted by their kind.

**The engine is for four Sparks.** The mover has much for one, two and three by now, most of it by
[christomitov](https://github.com/christomitov), and a program of its own that runs it on two. The engine can't start that yet.
[What there is, and what hasn't been compared](docs/port.md#fewer-than-four-sparks).

Until 24 December 2026, four kernels of the prefill left rows out in long prompts, or stopped the mover. They are
repaired. On 25 December four kernels of the drafter stopped the GPU: they write 16 bytes at once to an array that was aligned
to 4. That is repaired too, and the tests see such places now. A launch with too few blocks, which had left
the rows out, is refused by the kernel's contract now. 27 of the contracts can't say how many are needed, as only the launch or
the GPU knows it, and they give the reason. [What each check can't see](mover/README.md#what-each-check-cant-see)
says how this could go unnoticed.

**Two changes to the kernels haven't run on Sparks yet either:** these contracts, and the machine code of all kernels. NVIDIA's optimizer makes it
now, and LLVM's did before. What the sections below say of Sparks and GPUs is about the code before both.

What there is:

| Part | What its contract says | State |
| :--- | :--- | :--- |
| `plan` | KV pages and capacity; which prefill slices share a forward pass, with every slice in one pass exactly once and no pass that could have been fuller | Proved |
| `order` | Which prompt prefills next, and that a long one waits for at most 3 short turns | Proved |
| `pool` | The page tables: no page is lost, given out twice, or in one table twice, through growth, truncation, prefix sharing, forks and the copy before a write. Above them, the four tables of each slot: what a slot wrote stays readable, and it never writes to a page that another one reads. The pages that a fork copies to are free, so no copy overwrites what another slot has. A slot may also borrow free pages for a single pass, and they stay free | Proved |
| `admit` | What a request begins with, and which slots go for it. A request gets every page that it can come to need before it starts, so none runs out of them later. A slot goes only if the request doesn't fit without that, and it is always the one that the rule names. A request is refused only if the slots that run leave no room, and then nothing has changed. After a request ends, there is room for the same one again | Proved |
| `resume` | What a prompt may reuse of another slot, and how it goes on from a checkpoint, also from one shortly before the end of another prompt: each row that counts is computed by the same kernels, from exact inputs, as in a prompt that reuses nothing. It takes the least work of all plans that do that. The other slot may still run, and then a prompt can wait for it, but never for one that waits itself. All ranks vote on it, and never end with different ideas of a slot, even if the network fails for some of them | Proved |
| `store` | Where the checkpoints near the end of each prompt lie in memory: a slot only reads what was computed for its own tokens and has not been overwritten, exactly one rank keeps each row, and all that can be kept is, unless there is no room | Proved |
| `accept` | Which draft tokens a slot takes after a pass that verified them: for any model, exactly those that it gives one at a time. Each row that the slot keeps was computed from those tokens. If a row has numbers that aren't any and its token is needed, the text ends there with an error. Another token that was tried in place of a draft goes on just as if it had been the draft | Proved, for drafts that are compared with the model's own tokens |
| `vocabulary` | What a token is: one of the 129,280 numbers that the model knows. It has no code. All packages that hold tokens use it to say that theirs are some | Proved |
| `serve` | The loop that ties `admit`, `pool` and `accept` together, from a request to its last token: if the GPU computes each part of a pass rightly from the rows that the part reads, every request gets exactly the tokens that the model gives one at a time. That holds whatever else runs, whatever it shares with other requests, whatever is evicted, and whichever drafts it gets, also after others were cancelled, and if it waited for another request and then went on from that one's rows. No part of a pass writes to a place that another one reads or writes. If a request needs a row whose numbers aren't any, it ends with an error, nothing of its slot is used again, and the others go on. A request that runs alone may try other tokens in place of its drafts, in slots and on pages that nobody has, and that changes nothing for the others either. Each pass that runs something brings the end nearer | Proved, for drafts that are compared with the model's own tokens. Not in it yet: the ring of a slot's last rows, and the other ranks |
| `weave` | A long chunk of a prompt may stop between two layers, let other passes run, and go on. Meanwhile requests come, end and begin again. The chunk still has the same rows and pages when it goes on, nothing else writes what it reads or reads what it writes, and what it has half written spoils nothing for the others | Proved |
| `cut` | Where such a chunk stops: only before a layer where it may, and if another long prompt waits, at the last one that is in time for the next tokens of the others. It learns from each piece what a layer costs | Proved, in whole microseconds |
| `turn` | Which slots run in the next pass, by the rules of `order`. Each request whose prompt is read gets at least one token from every pass. A prompt can wait for another one with the same start. While any request is left, something runs, whoever waits for whom. So with `serve` the loop never stalls | Proved |
| `step` | What the GPU does next, from all of these: a pass, or some layers of a long chunk. Each brings the end nearer, so the loop always ends. After each piece of a chunk, those that make tokens go first, and the chunk never waits for more than three passes in a row | Proved |
| `slabs` | Which slabs of pages get memory before a request starts, how many are tried if there isn't enough, and which ones lose it when nobody needs them. It also says when asking is in vain, so that a request that waits isn't planned again in each pass | Proved |
| `kinds` | Which pages of memory the weights get at the start, so that what a layer reads together lies in pages of one kind. Each page is given away once or is left over, and the pieces are all of the weights. The mover can't call it, so it has the same functions in Rust | Proved, and the mover's functions compared |
| `share` | What rank 0 tells the other ranks of each pass: the pages to copy, the tokens, and what has changed in the page tables. A rank accepts exactly the messages that rank 0 writes, and finds the very same work in them | Proved |
| `lead` | Rank 0's side of that: the message for a pass has exactly the parts and pages that `serve` planned, and every copy since the last pass. It knows which slots' tables the ranks have already, and looks at the pages of the others only. Each branch is one more part, with its own slot and pages, and its copies come last | Proved |
| `begin` | What a prompt starts from, and which orders for the mover follow: a slot as it is, one whose pages it shares, or a checkpoint, the best first. After each step, what the mover has of a slot is what the engine remembers of it. After a numerical fault, nobody goes on from a slot that has any entry in common with that request | Proved |
| `forwards` | In which passes the parts of a turn run, and which token belongs to which part. Each part runs exactly once, and short chunks of prompts run together | Proved |
| `stage` | What the mover has at each moment: which slabs have memory, how far each slot is, what of it is still open, which checkpoints there are, and which branches or chunk wait for their next part. An order gets out only if the rules of that state allow it, and then the state after it is the one that the rules name. It refuses some orders that the mover would take although the result would be wrong | Proved. That the mover takes whatever `stage` takes is tested, not proved |
| `drive` | The engine's loop: requests come in, orders for the mover go out, its answers come back, and tokens go to the requests | Its steps are proved, and that no order is forgotten or passes another. All passes of a turn together have each part of its plan once, and the mover hears how many rows of each stay. If a turn has a branch, the mover hears which tokens the request got. What the engine remembers of each slot fits what the mover has the whole time, from the first order on and in the middle of a turn. A page that is still to be copied keeps its memory. Both sides agree which slabs have some. `stage` takes every order about that, and about checkpoints, about prompts that begin, about drafts, and the choice of a first token. In fact it takes every order, also each pass with branches. So the driver can't come to a point where its own next order is refused, and has no error for that. Whatever goes out fits in one message, also several orders in a row and the longest pass. It only rests when no slot has a request, and while one has, there is a next part to run. Each request with a slot has its line in the driver's list the whole time, and each row of a pass has such a request. A turn has up to 192 rows that make tokens, and up to nine for one slot, which is what the mover takes. Before each pass it has just the masks that the pass needs. Each pass of a turn, and each piece of a chunk that stops between two layers, has a form that `stage` takes: it has some rows and never too many, each slot is there once, it only ends a prompt or stops where it may, and it begins where its slot is. For text and pictures, with drafts, and for answers that follow a schema. The pixels that a GPU gets belong to the picture under whose key the engine keeps the result, and each row gets the mask of its own place. |
| `shown` | Which pictures the mover has, and where they are in the text of each slot. An order gets out only if the mover takes it: no picture goes while a text needs it, and no pass runs over rows of a picture that isn't there | Proved. The mover has checks of its own, and [random orders](mover/README.md) get the same answer from both |
| `orders` | What the engine tells its mover, the process that drives the GPU. Each order's message means that order and no other, and only orders that the mover takes can be written. Of an answer the engine knows at each moment if it is whole, how many bytes are missing, or that it is none | Proved |
| `cards` | How the four movers find each other: what each one gets and answers until their network cards are connected. All ranks hear the same words and take the same step, so if one can't go on, or has other settings, all stop and say why. Messages between the CPUs go by RDMA only if each rank can reach each other one | Proved |
| `links` | How the four ranks reach each other over TCP: what one receives is what another sent, whole and in order, or the links are broken and stay so. Every wait ends by its deadline. A vote says yes only if all ranks said yes, and no two ranks end it with different results. No rank goes on with one of another build, job or number, or with one whose settings differ | Proved, if TCP keeps the order of its bytes |
| `crew` | One order at a time, the same on all ranks: what rank 0 sends, what each other rank gives its mover, and when an order is done. The movers of any two ranks were given the same, but for `Load`, and for slabs that one of them had no memory for | Proved |
| `ranks` | The loops around `crew`: rank 0's, which passes each order on and gathers the answers, and that of the other ranks. At every moment, what is in the pipe to a mover is a front of the orders that `crew` gives it. Before that, how the ranks meet and connect their network cards | The loops are proved. Not stated: that these are the words that rank 0 sent, which `links` says for each message, and anything about the start but that it ends without a panic |
| `engine` | The program itself, one per rank, with a mover beside it. [launch](launch) starts and stops all four of each | Proved never to panic. All four [start, serve clients and stop](#what-was-checked) as real processes with stand-ins for the movers. Not proved yet: that it always answers. It has [run on four Sparks](#on-four-sparks) |
| `pipes` | The two pipes between an engine and its mover, and how much memory Linux has left | Proved |
| `settings` | What an engine is started with. Each setting is there once, with a value that it can have, or the engine says which one is wrong and doesn't start | Proved |
| `rounds` | What the four ranks send each other in the ring: which piece goes to whom, in which step, on which rail and to which place. Then each rank has every byte exactly once and in its place, each sum has each rank's part once, and no two ranks send to the same one in a step | Proved. `mover-ring` makes the calls |
| `mover`, `mover-common` | The process of each rank that calls CUDA, in Rust. It takes orders, launches the kernels in the right order, and decides nothing | [Traced](mover/README.md) as each of the four ranks against the original on a stand-in for CUDA, as far as it is ported. The passes for plain text have [run on four Sparks](#on-four-sparks) |
| `mover-pack` | Says before a start whether the mover can take a pack of weights, and why not. It is the mover's own code for that, without a GPU | [Tested](mover-pack/README.md) with made-up packs, and run on the real ones of all four ranks |
| `mover-ring`, `mover-disk` | The calls to the network cards and to the disk, in Rust. They decide nothing: `rounds`, `reads` and `store` do | [Tested](mover-ring/README.md) on [stand-ins](mover-disk/README.md) for libibverbs and the kernel, and [on four Sparks](#on-four-sparks) at a switch |
| `mover-kinds` | Which of two kinds each page of memory has, found from how long the GPU takes to read sets of them, and the functions of `kinds` in Rust. A wrong answer only costs speed | [Compared](mover-kinds/README.md) with the original's. No GPU has run it yet |
| `engram` | The rows that two layers look up in a table on the disks of the four ranks: which ones, who has them and where, what stays in memory, and what is sent to whom. Each rank gets exactly the rows that it asks for, each once. No byte is read outside of a file's rows, and the memory never gives one row for another | Proved. What moves the rows is in Rust, in `mover-engram` |
| `copies` | Drafts that are copied from a slot's own text: `find` takes what comes after the longest of the last 16 places that end as the text does, within the last 65,536 tokens. The copy stands in the text, and up to 64 tokens before it are the same as at the end | Proved |
| `fields` | Where the values of an answer's fields stand in its prompt: the next one in the same column, or behind the same key of the next record. It looks only near one place, so a long prompt takes no longer | Proved |
| `edits` | Drafts from earlier text that repeats with changes: a cursor stays in that text, and what differs is learnt within the request, as the next value of a field, another word, or a piece that is put in or left out. The draft ends where nothing explains what comes | Proved |
| `shares` | How the rows of a pass are shared among slots: `share` gives each slot some of its up to eight drafts. No other way to share them, with a number of rows that the GPU has a form for, brings more tokens for its time. A pass never has more than 192 rows, or more than it may have | Proved |
| `chances` | How likely a draft is accepted, from the two numbers that the drafter gives for it, and without floats. The logarithms and powers are the sums that `specs` has, digit by digit. A number that is none, or beyond 0 and 1, does no harm | Proved. How near the sums are to the real functions is measured |
| `tree` | Which drafts of a single stream are checked when nothing is random, and which second token beside them. `best_tree` and `best_line` try all: no tree with one draft or more, and no line, brings more tokens for its time | Proved. The prices of the passes are measured, and set |
| `earns` | How much a microsecond is worth to a single stream, from what its last passes brought. It stays between 20 and 180 tokens a second | Proved |
| `routes` | Which experts the rows of a request's tokens went to, for up to 64 different tokens, and how many new ones another token would bring into a pass | Proved |
| `branch` | Which drafts of a single stream are checked when its tokens are drawn, and which second token beside them, with up to two after it. No line of drafts and no tree with a branch brings more tokens for its time, by the numbers of the drafter and the known experts. It also says when it is worth to ask the drafter what would follow a second token | Proved |
| `limbs` | Turns the choice of `tree` or `branch` into tokens: the drafts that stay, the other token and what follows it, and the question to the drafter. A token that the drafter doesn't have is never sent | Proved |
| `guess` | Drafts from tables of what followed what in a request's own text, for where a copy of it isn't worth it | Proved |
| `habits` | What a request's drafts did in its last passes, and what that says about the next ones: how many tokens in a row are accepted, and how far copies from the text are right. `choose` takes the length of a copy that brings the most tokens for its time, and no other length up to the limit brings more. Only the request's own passes count | Proved |
| `drafts` | Where the drafts of each slot come from, and how many of them a pass checks, for up to 64 slots that decode: `plan` before the drafter runs, `cut` after it, and `learn` after the pass. A pass never has more rows than it may, and no draft stands after a request's last token or the model's last position. No other way to share the rows brings more tokens for the time. What a request learns comes only from its own drafts | Proved |
| `misses` | What the model chose after the last wrong draft, as a second opinion on the next drafts. It changes how likely the drafter's tokens are, but no token comes in or goes, and chances that add up to at most 1 still do | Proved |
| `alone` | The drafts while the engine has one request: how deep the drafter goes, whether a copy from the text is worth more, how many of the drafter's tokens are checked, and what of the text follows them. All of it comes from the request's own last passes and from fixed prices | Proved |
| `guesses` | The drafts of all requests that write, from one pass to the next: what the drafter is asked, what the pass checks, which other token it tries beside the drafts, and what each request learns from it. No draft stands after a request's last token or the model's last position, a pass never has more rows than it may, and a plan goes only with its own request and only while its text is the same | Proved |
| `digest` | SHA-256, whole or in parts: the result is what the standard's formulas give, written out in `specs` | Proved |
| `tokens` | Text to tokens and back: cutting a text into pieces, joining bytes by the merges, special tokens, places for images, and reading an answer as it comes. The merges are applied exactly as the rule says, though a tree finds the next one. The tokens of a prompt say the prompt again, for every text, and an answer reads the same however its tokens come. If there is only room for so many tokens, it stops at the word that fills it, and says so exactly if all of them are too many | Proved |
| `chat` | The prompt for a conversation: messages, tools, calls and their answers, thoughts, and tasks. The result is exactly what `specs` spells out. It has a place for each image, and no others. No text of a user, a system message or a tool can pass for a special token: two conversations that differ only in such texts have the same special tokens, if their last turn begins at the same message | Proved |
| `shelf` | Where parked conversations lie on the disk, and each step that changes it. It may crash after any step, and each write that wasn't synced may be there, or not, or torn. Still every record that is found afterwards has all of its own data, every stored one is found unless it was dropped, and no block with data is forgotten. That holds whatever is asked for in between and whichever step fails | Proved, if no torn entry has the right SHA-256 |
| `label` | The bytes of that file: what is written is read again as it was, and an entry that is accepted has only blocks that exist, none of them twice | Proved |
| `recall` | Which stored conversation a prompt gets back: the one that leaves the fewest rows. What to read into which place, so that nothing is overwritten that the GPU still copies, and when to give up. How fast to write, which slot is stored next, and that all ranks use the same record or none does | Proved |
| `calls` | The thinking, the text and the tool calls in what the model writes, whole or as it comes. A call that is written as it should be is found as it is. However the text is cut into pieces, the events are in the end the same. What was sent is never taken back, nothing is lost or sent twice, and text waits only while it could still begin a marker | Proved |
| `stops` | Where an answer ends: at the first stop sequence in its text, or because the engine is done. The text that is sent is exactly the text before that, and it waits only while it could still begin a stop sequence | Proved |
| `answers` | The answers of the OpenAI and Anthropic interfaces, whole and as a stream, byte for byte. A JSON reader gets each text back as it was. A custom tool gets the text that the model wrote for it, however its call was cut. A client can take the events apart again, whatever the model or a request wrote. A client that puts the pieces of a call or a text together has in the end what the whole answer has | Proved |
| `together` | How long an engine with nothing to do waits for more requests before it starts the first one, so that those that come together are read in one pass. The start is never later than 5 ms after the first request, however many come, and no request that was counted already makes it later | Proved |
| `pace` | When the tokens of each stream go out while a long prompt is read, and how long the engine may leave the streams waiting. No token is lost, sent twice or out of order. Nothing is held when no long prompt waits, or after a request ends for whatever reason. A held token goes out by the time that the rule promises, however many come after it, and the engine never gets more time than every reserve lasts | Proved, in whole microseconds |
| `replies` | The answers that `/v1/responses` keeps, so that a later request can go on from one. A conversation is a chain of turns, and answers to the same turn share all before it. It keeps all its items in order for as long as an answer or a request needs it, whatever is deleted. After each call there are no more answers and bytes than the limits say, and none that is too old. The first to go is the one that nobody asked for longest | Proved, with sizes that `replies` counts itself |
| `gauges` | What the server counts itself, and the whole answer to `/metrics`. Whoever reads the text line by line finds each name with its number, and no others. The server's numbers follow from all that has happened. Each bucket has the count of all times up to its bound. In the text no bucket has less than the one before it, and the last one has the count of all. Fractions have the digits that `{:.6}` gives, and the text has at most 12,000 bytes | Proved, without floats |
| `lists` | The tokens and merges of a file `tokenizer.json`. They are exactly those that stand in it, in its order: written out again, each is what the file has there. A file is refused only if a part is missing, is of another kind, or has an ID that is too large | Proved |
| `json` | JSON: which texts mean which value, by the grammar of RFC 8259 and up to 64 levels deep, and anything else is refused. What the writer writes reads back as the same value | Proved |
| `responses` | What a request to `/v1/responses` asks for: its fields, its tools and the conversation, with the items of the answer that it goes on from. It refuses what the original refuses, in the same words and in the same order, and says what does nothing here. The answer of a tool needs an earlier call. Many tools, calls or items take no more time each than a few. The answers that need no engine are here too | Proved |
| `respond` | What the client of a response gets for the engine's tokens, whole or as a stream of events, and what is stored of it. A stream's events have numbers without a gap, each item is opened and closed once, and what the last event has is what the others said. Only a response that is over without an error is stored, with the items that its client got | Proved |
| `talks` | The conversations of `/v1/responses`: which stored response a request goes on from, and what a client gets that fetches, deletes or cancels one. While a request runs, the conversation that it goes on with stays as the model saw it, whatever others delete. A response that is stored can be fetched at once, if there is room for it at all | Proved |
| `clerk` | What `desk` wants of `talks`, one thing after the other, until nothing is left. A conversation is only kept for a connection that is there: when that goes, so does its conversation, whatever the clients do | Proved |
| `intake` | What a request wants: a page, an error in the format of its own interface, or something for the engine, with its prompt in tokens. It is exactly what `specs` says for the bytes of the request, and a conversation waits there until its pictures are read | Proved |
| `errands` | What takes long in a request: its JSON, and the tokens of its prompt. Threads do that, so the engine goes on with all others. There are three lines by size, and in each the first to come is the first to begin. What a thread gives is what `intake` says for a request of the same connection, with this engine's vocabulary and rules | Proved. Not proved: that each request gets its result, and that a thread ends |
| `job` | What the client of a running request gets for the engine's tokens, by way of `tokens`, `stops`, `calls` and `answers`. However many tokens come at once, a whole answer is the same, and a stream says the same in the end | Proved. An answer that would get longer than its limit ends with an error |
| `seat` | One connection, from its first byte to its last. Whatever happens and in whatever order, its client gets one answer at most, and if the engine makes it, it is the one for the tokens of its own request. No byte is lost or changes its place, nothing comes after the end, and the engine is told of each request that nobody waits for any more | Proved |
| `desk` | All connections of the server, without a system call. Each event reaches the connection that it is for, and each connection gets the tokens of its own request, held back by `pace` while a long prompt is read. When the engine is gone, nobody waits for it any more. It also counts for `/metrics` | Proved |
| `door` | The sockets of the clients around `desk`: which files to wait for and until when, and the calls that take connections, read and write | Proved: it never panics, no number overflows, a response is stored before its client hears of the end, and no conversation stays for a client that is gone. Not proved: that a socket gets the bytes that `desk` has for it |
| `looks` | The pictures of the requests, on their way through `pictures`. Every request gets those of its own files, all of them and in its order, whoever else comes, leaves or waits. Every byte of a file goes out once and in order, and an answer counts only for the file that was sent last | Proved |
| `decimal` | Numbers in decimal: whole ones in a range, the bits of the nearest `f64` and `f32`, the fewest digits that read as an `f64`, and the text that `{:.6}` gives, also for a quotient of two counts. All of it is computed without floats | Proved |
| `http` | HTTP/1.1 for the server. A request is read from its bytes as they come, and any way to cut them gives the same request, which ends at the same byte. It is refused if two readers could disagree on where it ends. Responses and events: a reader gets back what was written | Proved |
| `ask` | What a request asks for: its parameters, stop texts, tools, pictures and messages, for `/v1/chat/completions`, `/v1/completions` and `/v1/messages`, with the same limits, defaults and errors as the original. Each picture that a message shows is there. The answers of tools are put in the order of their calls, and none is lost. Two salts never share a number | Proved. Missing: making pixels from the pictures, and the prompt from the messages |
| `gates` | Which BF16 compressor gates have one score or 512 per token, and the exact byte range of the scores of any rows | Proved for the layout model. The mover computes the offsets in Rust |
| `reads` | Reads from the disk: how they are cut up, and when a batch is there. The pieces are the bytes that were asked for, each once and in its place, and a batch counts as read only if each piece had exactly one answer, with all its bytes | Proved. `mover-disk` makes the calls |
| `wire` | What the four ranks tell each other: each message decodes to what was sent, anything else is refused, and each rank runs a prefix of rank 0's commands in its order. What a step leaves goes with the next message, and the ranks do the same as if it had come alone | Proved |
| `schema` | Reads a JSON schema, and makes a grammar of it that accepts exactly the texts that the definition of the schema's meaning names. It says which schemas are supported, and refuses all others, like the original. It also reads the field of a request that asks for one | Proved |
| `grammar` | Follows an answer byte by byte, and takes a byte exactly if some right text goes on like that. So it never gets stuck, and an answer that is complete is right | Proved |
| `masks` | Which tokens may come next in such an answer: exactly those after which it can still be completed, and the end only when it is complete. Also after a few drafts | Proved |
| `forms` | Which requests have to follow a grammar, and where each is in its answer. Whatever the GPUs give, the client only gets the beginning of a right text, and all of one if the answer ends as a whole one | Proved |
| `sieve` | Which token a row gives if only the likeliest may come, by `top_k`, `min_p` and `top_p`. If the mover says the truth about the row's logits, it is the one that the definition names. The sums are whole numbers, so their order doesn't matter | Proved |
| `redraw` | Which rows of a pass are looked at again for a grammar or a filter, in rounds until each row that counts has its token. No token that a grammar refuses gets through, whatever the mover says, and there is always an end | Proved |
| `passes` | A program around `plan`: if it exits with 0, it has read all its input and written the whole plan of it | Proved down to its ARM64 machine code |
| `paging` | Where the experts of a model lie that doesn't fit into memory: how many places each layer gets, which expert goes when another one comes, and when memory that was lent has to be back. A model of what `mover-paging` does, and nothing runs it | Proved of the model, not of the Rust |
| `tp_exec` | The rules of `mover-exec` for one to four Sparks: which drafts are taken, how a prompt is cut up, and from where it may go on. Nothing runs it | Proved of the model, not of the Rust |
| `tp_collective` | What two to four Sparks send each other and add up, in which order, and when a slot may be written again. Nothing runs it, and `rounds` has the schedule that the engine uses | Proved of the model, not of the Rust |
| `mover-paging`, `mover-exec` | The mover's rules for experts that are read from the disk, and for passes on fewer than four Sparks, in Rust | Tested by themselves, and not compared with ds41-fast |
| `kernels` | 1,321 kernels in Rust for NVIDIA's cuda-oxide, for all that ds41-fast can reach with this model ([its kernels](kernels/launched.txt)). The others [stay out](docs/ds41-fast-bugs.md#kernels-that-nothing-launches). A verifier checks of the simpler ones that they stay inside their buffers, that no two threads write to the same place, and that the threads of a block meet at each barrier. The others check each access while they run | The same bytes as the C++ kernels [on a CPU](tests/ptx) for the 1,262 that four Sparks need, and for 1,221 of them [on a GPU](#the-kernels-on-a-gpu) |
| `images` | An image in a request: its size, how many patches and tokens it gets, and which rows of a part of the prompt are its. The plan is the one that the original computes with floats, for every size. Whatever is too large is refused before anyone reads its pixels | Proved |
| `gallery` | Which rows of an earlier prompt with images can be used again, and which image is which. Two images are the same only if their bytes and the weights are, unless two texts with the same SHA-256 are found. No row is used again if it depends on another image | Proved |
| `pictures` | A program that reads the pixels of a PNG or JPEG and makes the numbers that the model reads. It is in Rust without `unsafe` and without other crates | Compared, and not proved |

[docs/port.md](docs/port.md) has what comes next, and what is left of ds41-fast.
[docs/running.md](docs/running.md) has the steps to a first start on four Sparks.
[docs/ds41-fast-bugs.md](docs/ds41-fast-bugs.md) lists the bugs that the port found in the original, and which release fixed them.

## What "proved down to its ARM64 machine code" means

The Sparks have ARM64 processors, and Rattle compiles for x86-64. [rattle-arm64](https://github.com/christopherowen/rattle-arm64/tree/main/rattle/ports/arm64)
adds a small verified backend for ARM64 Linux. `tools/arm64.sh` uses it to make an executable, and AnTT's core, the
proof checker that Rattle is built on, checks that these bytes, run by Linux, keep the program's claim. Neither
Rattle's compiler nor the backend has to be right for that. The same goes for the
[passes](https://github.com/christopherowen/rattle-arm64/tree/main/rattle/ports/arm64#the-passes-over-mir) that inline a program's functions before
the backend compiles it. A mistake in them can only give a program that is slow or needs more of the stack, or none at all.

The backend leaves out a function that it can't put into valid instructions. A call of it ends the program as a stack overflow does,
which the claim allows, so no proof refuses such an executable. `tools/arm64.sh` does, and makes none if the backend left out any function
that the program can reach. `tests/left_out_check.sh` tests that, with a program that a wrong bound in the backend leaves without some.

Three programs are proved so far:

- `engine`, the whole engine but for the movers: the server, the step loop, and what the ranks say to each other. Its claim
  is that it never panics, uses no memory that it doesn't have, and makes only system calls that Rattle allows, with
  buffers of its own. What it says to clients, ranks and movers is proved of the Rattle code, not named in the claim.
- `tests/serve_run`, the step loop alone, with the same claim, and it only reads its input and writes its output.
- `passes`, whose claim is all that it is for.

All ranks run the same `engine`. What the movers do on the GPU isn't proved.

What does have to be right: the claim itself (a program's folder `claim` and the specs that it names), the models of ARM64's
instructions, of Linux's calls and of its loader, Rattle's semantics, and AnTT. The claim holds for all
arguments and every environment. The process may stop if its stack or memory runs out. Rattle is a research preview that its
authors say isn't maintained or audited.

Rank 0 of `engine` [starts threads](docs/engine.md#requests-on-threads-of-their-own), and ARM64 lets other threads see what one
stores in another order than x86-64 does. The backend has a second theorem for that, `pieces_run_well_on_arm`. It is about ARM's own
rules for memory and any number of threads. `tools/arm64.sh` states and checks both for each program that it makes. The second one
doesn't promise that a process ends, and neither does the claim.

**The claim is about Linux with pages of 64 KiB**, as in NVIDIA's kernels whose names end in `-64k`. A Spark may also run one
with pages of 4 KiB (`getconf PAGESIZE` says which), as the four of the next section did. The same executable runs there,
and that is tested, but the proof about its machine code doesn't cover it. The proofs of the Rattle code don't depend on it.

## On four Sparks

On 25 December 2026 four Sparks at a switch ran this and ds41-fast at `d29e908` one after the other: driver 580.196.07, kernel
7.0.0-1027-nvidia, the packs of version 1214, 8 slots, 1,048,576 tokens, temperature 0. Both had the
[digests](tests/digests/README.md) of each layer. This one had its drafts. ds41-fast ran without them (`DS41_SPEC_K=0`) and kept
no prompts (`DS41_PREFIX_PARK=0`): that is what one token at a time gives, and drafts must not change it.

| | Real weights | Made-up weights |
| :--- | :--- | :--- |
| Answers, whole | 56 of 56 the same | 90 of 90 the same |
| `/v1/responses`: the same chats, whole and as a stream, and a second question that goes on from a stored answer | 25 of 25 the same as in the chat | not run |
| Rows that both have a digest of, after each layer and on each rank: one client with prompts from 1 to 8,000 tokens (made-up: 16,000), then 4 and 8 clients at once (made-up: 2, too) | The same | The same, in 2,800 passes |
| [Long prompts that begin alike](docs/running.md#long-prompts-that-begin-alike), of 8,001 to 9,204 tokens | 8 of 8 answers the same, with 2,816 to 8,001 tokens reused in four of them | not run |
| From `start.sh` to the first answer | 40 seconds | 40 seconds |
| Drafts that the model took | 3,685 of 5,406 | None, as it should be: nobody can guess what random weights say |

The engine was 49d27604…, the mover with digests 7e136d3f…, both of e7639c30. `tests/digests/all.py` compared the rows. Without
drafts c0ad21c1 had gone through the same before. What this doesn't show:

- Rows that have [no digest](tests/digests/README.md#what-it-doesnt-see): those of passes with more than one slot, and all but a
  rank's last 128 in a pass. With drafts a pass has several rows, so fewer passes have a partner in the other log.
- How fast it is. It is slower than ds41-fast, mostly between two passes.
- Drafts at a temperature above 0.
- A ring of cables, more than 8 slots, hours of work, and a kernel with pages of 64 KiB. These four had 4 KiB.

### The kernels on a GPU

`tests/ptx/card.py` launched 1,221 kernels on one Spark in 4,743 of the tests' cases, with the machine code of ds41-fast's
library and of the mover, whose optimizer was still LLVM's. 4,641 cases gave the same bytes. In 88 ds41-fast differed from
itself in a second run. The other 14 are no faults:

- 7 have a `nan` on both sides with other bits, or a runner-up that depends on which thread comes first. Over 25 runs both programs
  gave one of the same two.
- 4 say which of two broken rows was reported, and that is the one that comes last.
- 3 have other numbers in rows that both programs have added up already and thrown out of the cache. Their sums are the same.

Not in this test are 15 kernels that read by tensor maps, since the tests make theirs for the interpreter, 14 that scan the
model's head, since their tests only run a few blocks, and one that does nothing.

## What was checked

- All proofs, by a full build. No axioms are added, and nothing is left out.
- Against the C++, on random input:

| Part | Compared with | Result |
| :--- | :--- | :--- |
| `passes` | `group_prefill_slices`, byte for byte | 16,000 requests with the x86-64 executable and 2,400 with the ARM64 one under QEMU, all the same |
| `pool` | `Ds41KvPool` with a simulated GPU | 4.7 million operations. Tables and counts are the same but for the pages' names, and each slot reads what was written for it |
| `order` and `plan` | `plan_interleaved_prefill`, `prefill_must_yield_after_chunk`, `engram_queue_lookahead::pick`, `kv_fork_pages` and `kv_valid_capacity` | 1.1 million turns, 340,000 choices of the prompt to read ahead for, and 640,000 page counts, all the same |
| `resume` | `Provenance`, `plan_best`, `checkpoint_gate`, `choose_live_donor`, `run_resume_admission`, and the plans, costs and boundaries of Layer-20 checkpoints | 5.5 million questions. The same, but `resume` finds a way for some long continuations that the C++ refuses |
| `begin` | What `ds41_submit` does before a request has a slot, with `ParkedSlotPrefixManager`, `Provenance`, `plan_best`, `checkpoint_gate`, `choose_live_donor` and the limits on parked slots, and a simulated mover | 480,000 requests in 1.5 million passes. The same, with [some differences on purpose](docs/port.md) |
| `store` | `l20_ckpt::Store`: every block, share, window and eviction | 6.5 million operations with 42 million numbers, all the same |
| `cut` | The adaptive policy of `ds41_prefill_slice.hpp` | 2.6 million pieces, 860,000 times to wait or not, and 5.5 million costs, which differ by 0.006 ms at most. 48 choices differ by rounding, 24 on purpose, and 8,570 because the C++ [stops too late](https://github.com/christopherowen/ds41-fast-rattle/blob/8587ab80df9f32db041a06359d403af69117fab4/docs/ds41-fast-bugs.md#12-a-long-prompt-stops-later-than-it-could) |
| `wire` | The C++ encoders and decoders, which way a message goes, and what goes along with it | 4.2 million requests. The same, but `wire` refuses more of the messages with a changed word |
| `links` | `parse_peers_csv` | 100,000 lists of ranks. 23,000 are the same in both, and the C++ takes 1,150 more |
| `orders` | The mover's own reader and writer, which are in Rust | 200,000 orders and 200,000 answers, half of them damaged. Both sides take the same ones and refuse the same ones |
| `reads` | `split_requests_for_mdts`, `pad_count_mod8` and `CqeBatchTracker` | 800,000 questions, all the same |
| `engram` | `ExactHash`, `BalancedShardHeaderV2`, `EngramCoalescingPlan`, `SessionEngramReplayCache`, `compute_safe_engram_cache_mib`, and copies of the lines that share rows out | 46,000 questions, with 75,000 tokens hashed and 780,000 looks into the cache, all the same. `mover-engram` was asked the same. With it, four processes also fetched rows from made-up tables, [with what goes wrong](mover-engram/README.md#how-it-was-checked) |
| `digest` | `sha256.rs` of the server, whole and in parts | 40,000 messages, all the same |
| `tokens` | `tokenizer1214.rs` of the server | 4,000 vocabularies, with 240,000 prompts, as many answers that come in steps, and every character beside others of each kind, all the same. With DeepSeek's `tokenizer.json`, 122,854 texts of 25 MB with the same 9,098,755 tokens and 15,916 images, 20,000 answers, and the text of every token |
| `chat` | `encoding1214.rs` of the server | 20,000 conversations, as they are and with their messages in order, those that it refuses too. All the same but for 170 and 226 with an image where the prompt has no place for one: `chat` refuses these. 6,000 more with DeepSeek's `tokenizer.json`: their prompts have the same 1,838,936 tokens and 2,064 images |
| `shelf` and `label` | `nvme_kv::Store` and `Writer`, with real files | 42,000 calls and 16,000 records. The file is the same byte by byte, also after 3,400 starts with 970 damaged entries, but for [what differs on purpose](docs/port.md#where-it-differs-from-the-c-on-purpose). The C++'s `nvme_kv_ctl.py` reads it too. Then 2,200 power cuts, which kept, lost or tore any write that wasn't synced: each record that was found had all of its data, and none was missing |
| `recall` | `Index`, `rows_left`, `stored_len`, the chains, `SegmentList`, `Reader` with real files, and copies of `Writer::pace` and `nvme_kv_spill_one_locked` | 200,000 questions of one record, 21,000 searches, 10,000 payloads, 1,200 records read and 1.1 million other steps, all the same but for what differs on purpose: 755 searches gave a better answer |
| `calls` | `StreamingDsmlSseState` and `parse_completion` | 122,000 answers in 7.6 million pieces. The same events and the same whole answers, but the end of a broken call is [told sooner](docs/port.md#where-it-differs-from-the-c-on-purpose) |
| `stops` | `decode_step_with_stop_filter` and `run_stream_to_completion_with_stops_and_pending` | 203,000 answers in 3.4 million steps. The same text, reason and count, but `stops` always names the shortest of two stop sequences at one place |
| `answers` | `format_openai_chat_response_with_stop`, `format_anthropic_message_response_with_stop`, the code that writes in the three `serve_parsed_*_live`, and `Envelope`, `Output` and `generate` of `responses.rs` | 85,000 answers, each in 10 forms, with 1.9 GB of text, all the same byte for byte |
| `rounds` | What four `GpuDirectRingProxy` post, for all sizes that the engine asks for and for others, through a switch and over a ring of cables | 58,568 questions. 50,872 of them need 1,806,436 pieces, and all are the same |
| `together` | `BurstWindow` of `main.rs`, with a clock that the test sets | 20,000 plays with 412,000 looks at the time, all the same. With four real processes, five requests within 4 ms run in one pass |
| `pace` | `Hub`, `Ledger`, `Reserve` and `Pacer` of `pace.rs`, with a clock that the test sets, and the settings | 37,000 plays with 870,000 steps and 19 million tokens, all the same: what goes out, when the next one does, and the time for the engine |
| `replies` | `ResponseStore`, `History` and `Segment` of `response_store.rs`, with a clock that the test sets | 7,000 plays with 720,000 events, all the same: which answers are there, their bytes, what each one says, and all items of the conversations |
| `gauges` | The lines of `main.rs` for `/metrics` and all that they call, with `FrontendMetrics` | 42,000 answers with 4.4 million lines, all the same |
| `copies` | `PromptLookup::propose` and `propose_for_tail` | 236,000 questions about 8,000 texts, also ones longer than the C++ remembers, all the same |
| `fields` and `edits` | `ds41_edit_copy.hpp`, with a tokenizer for both, behind each token of answers that repeat their prompt with changes | 200 answers with 85,904 tokens: 45,733 drafts with 289,114 tokens, for the same reasons. The chances are at most 1.7e-6 apart |
| `shares` | `profiled_budget::plan` with the default `CostTable` | 100,000 passes with 1,487,054 slots, also ones at their limit: the same shares in all |
| `chances` | `profiled_budget::accept_probability` | 2 million questions, a quarter of them with a number that is none. At most 0.000023 apart, and the C++ is as far from the same formula in doubles |
| `habits` | `RunScore`, `AdaptiveWideCopyPolicy` and `copy_survival` | 701 requests with 1.5 million steps: 300,000 lengths of copies all the same, 299,000 means within 0.00014 and 1.2 million chances within 0.00000005 |
| `drafts` | The lines 2044 to 2745, 4002 to 4190 and 5691 to 5782 of `step_locked_tp4`, written again around `plan_depths`, `predraft_slot_cap`, `compute_predraft_compaction_plan` and the functions above | 496,176 passes of 133,183 requests, with 7,336,411 slots and 29,096,951 drafts: the same sources, counts and shares. 14 times two choices were so close that floats, doubles and the port's whole numbers can differ, and the comparison left out the 1,635 passes after these |
| `misses` | `WrongPathReuseState` and `apply_wpr_v2_multi_depth` | 284,877 passes with 1,197,851 guesses, 122,397 of them raised: all within 0.0000000005 |
| `alone` | `C1AdaptiveDepthState`, `StaticSpecCostTable`, `dual_conf_prefix_limit`, and the tail from the text of `step_locked_tp4` | 1,846,534 questions in 1,000,000 passes, 146,504 of them with a copy and 15,522 with eight drafts, and 61,165 cuts: the same answers |
| `guesses` | The order in which `step_locked_tp4` uses all of these | 598,220 passes of 102,695 requests that come and go, with 8,053,309 drafts, 123,657 of them from the tables of all requests, 61,167 cuts, 68,217 greedy trees, 30,046 of them with fewer drafts, 71,984 drawn trees and 16,685 branches, 3,427 of them taken: the same orders for the drafter, the same questions, and the same drafts and branches for each pass. 4 times two choices were so close that floats, doubles and the port's whole numbers can differ, and the comparison left out the 1,632 answers after these. Both sides are without [a few more things](docs/drafts.md#between-the-drafters-answer-and-the-pass) |
| `tree` | `select_verify_k_linear`, `plan_greedy_adapt_k_v2`, `plan_opt_tree` and `should_choose_linear_k8` | 3,400,000 plans, 720,811 of them with a branch and 89,733 with eight drafts: all the same |
| `branch` and `routes` | `Planner` and `History` of `ds41_c1_routing_tree.hpp`, and `should_choose_linear_k8` | 600,000 passes. 234,854 plans have a branch, 111,292 of them with more than one token, and 9,958 have eight drafts. 162,219 times they ask the drafter first. 322 times two plans were as good as each other, up to 0.000000015, and `branch` took the other one. All else is the same but for 23 passes with [a chance that is no number](docs/port.md) |
| `guess` | `TageRasPredictor` without its rules for brackets and names, which [nothing turns on](docs/ds41-fast-bugs.md#35-small-ones) | 6,000 texts with 5,848,500 answers, 2,311,660 of them with drafts: the same 16,391,218 drafts. The port gets [the numbers of the next place from the last ones](docs/drafts.md#how-the-tables-are-asked) |
| `earns` | `TreeRenewalState` | 300,000 requests with 3,745,805 answers: at most one part in 9 million apart |
| `kinds` | `read_in_layer`, `layers_of`, `border_of`, `Piles` and `build` of `ds41_page_kinds.cu`, with a memory that writes down what is asked of it | 40,000 questions about 5.1 million pages, all the same |
| `mover-kinds` | `PageSorter` of `ds41_page_sort.hpp`: the kind of each page from times, which the test makes up with noise, drift and failures | 300 memories, 124 of them sorted, with the same 2,748 launches |
| `images` | `plan_image_grid_1214` for all 100,045,652 sizes, `ds41_img_info`, the magic bytes, and the way of images through a prompt | The same plan for each size. 300,000 files and 30,000 prompts, the same but for [what differs on purpose](docs/port.md) |
| `gallery` | The keys of `FeatureCache`, `reuse_cap`, `chunk_vision_class` and `checkpoint_gate` | 800 keys and 4.06 million questions about prefixes. The same but for [what differs on purpose](docs/port.md): of 1.64 million checkpoints, 3,086 more go on, none fewer, and 11,963 with another first chunk |
| `pictures` | `decode_png_or_jpeg_rgb` with `stb_image.h`, `resize_and_pad_rgb` and `pack_patches_f32` | 93,500 made-up images, half of them damaged, and 1.1 million files that end too early. Always the same pixels, or both refuse. The original ends its process for 25 of the 60,000 in the last run, and `pictures` refuses those |
| `lists` | `from_hf_json`, on made-up files | 62,000 files. 39,966 have lists: 31,299 the same as the original's, and 8,667 where names of parts, brackets or IDs from 2^31 on make the original read something else. `lists` refuses 22,034, each for the right reason, and the original takes 9,166 of these. A made-up file of 2.7 MB with 128,800 tokens and 127,744 merges takes 0.3 s and 61 MB, loading them too. That and files of 2 MB with one deep or long part run on a stack of 256 KB. DeepSeek's own file has the same 128,000 tokens and 127,741 merges for both |
| `json` | `parse_json`, `to_json_string` and the error texts | 200,000 texts, 74,600 of them JSON, all the same |
| `decimal` | `str::parse` for `f64`, `f32`, `u64` and `i64`, `{:.6}`, and the fewest digits that read as an `f64` | 1,000,000 texts, 1,000,000 floats and 1,000,000 quotients, and the fewest digits of 2,000,000 texts, all the same |
| `numbers` | `python_number` and `to_python_json` for numbers, by `tests/talk_run` | 4,000 lists with 3,993,080 numbers, and 40,000 numbers in the middle of two shortest texts, all the same. 1 MB of one number took at most 1 s for each of 24 kinds. The dearest is `5e-324` |
| `http` | `read_full_http_request_inner`, with the body cut at random places | 100,000 requests: 60,495 the same, 31,239 refused by both, and 8,266 refused by one of them, all for a reason in [the port plan](docs/port.md) |
| `http` | the check of the host, the responses and the events | 100,000 orders, all the same |
| `responses` | `parse_request`, `parse_tools`, `check_tool_outputs` and `build_conversation` of `responses.rs`, and `serve` for the requests that need no engine | 120,000 requests, 9,400 of them after earlier items. 31,800 were read and the others refused. 400 answers without an engine. All the same. Then 60,000 more, 2,092 of them with a schema and 3,329 with one that isn't supported or isn't one: all the same |
| `respond` | `serve` and `generate` of `responses.rs`, with an engine that gives the same tokens in the same steps | 120,000 answers, whole and as streams, and what is stored of them. All the same but for the few hundred where a broken call [ends the answer sooner](docs/port.md#where-it-differs-from-the-c-on-purpose) |
| `talks`, `clerk` and `desk` | `serve` of `responses.rs` with its `ResponseStore`, for whole conversations: clients create responses, go on from earlier ones, and fetch, delete or cancel them, several at once and in pieces. Some leave early, and some stores keep only a few | 600,000 clients with 965 MB. 113,000 requests got to the engine, 38,000 of them after an earlier response, and 51,000 answers were streams. All the same but for broken calls, as above |
| `desk` | The other three interfaces of `main.rs`, with clients that come in pieces, read slowly or leave | 120,000 clients, 31,700 of them with a request for the engine, and 3,900 that still waited when the engine was gone. All the same |
| `intake` | All that `main.rs` and `responses.rs` do with a request before the engine gets it, for the four interfaces | 120,000 requests, 917 of them for an answer that follows a schema, and 1,616 with a schema that isn't supported or isn't one. Both give the same error, or ask the engine for the same |
| `job` | All that `main.rs` does with the engine's tokens for the three older interfaces, whole and as streams | 24,000 answers, all the same byte for byte |
| `ask` | `parse_chat_messages_with_images`, `parse_tools`, `tool_schema`, `tools_requested`, `is_mandatory_tool_choice`, the order of the answers of tools, `python_number` and `cache_salt_id` | 100,000 bodies with 191,000 messages and 31,000 calls, 48,000 of them read and the others refused in the same words. 100,000 numbers, values and salts. All the same |
| `admit` | The admission loop of `ds41_submit`, `KvAdmissionBudget`, `ParkedSlotPrefixManager` and `Ds41KvPool` together, with a simulated GPU | 1.45 million operations. The same choice, slot, evictions, tables and order of last use after each |
| `schema`, `grammar` and `masks` | `CompiledSchema`, `SchemaMask` and `SchemaSession` of the server, with made-up vocabularies | 200,000 requests with schemas, right, wrong and hostile, all the same: 118,000 schemas are supported by both, 78,000 refused by both, and 1.7 million rows of tokens have the same bits |
| `sieve`, and `weigh.rs` of the mover | `ds41_sampler.hpp`: what a request's filters come to, and the token of a row | 20,000 settings and 20,000 rows, 47 of them with the whole vocabulary, all the same |
| `masks` | `check_sampled_row` and whether a fault puts shared entries in doubt | 2,496 cases with 416 distinct inputs, all the same in the Rattle interpreter |

`accept`, `serve`, `weave` and `step` have no counterpart in the C++ that could be called alone: there they are in the
middle of files of thousands of lines. `share` and `lead` differ from the C++ on purpose. For all but `accept`, and for
`turn`, `tests/serve_check.cpp` plays the GPUs of four ranks with a toy model. Each rank has pages of its own, and every
token depends on all that a slot reads through its page tables on all four. Ranks 1 to 3 are processes that know only
the messages from rank 0. It runs the parts of a pass in any order, and a long chunk in pieces with other passes between
them. If one request writes alone, it also tries other tokens in place of its drafts. In 200 random schedules with
400,000 requests and 7.75 million tokens, each request got the tokens that the model gives alone. 22,000 of them were
cancelled, and 11,600 waited for another one. 131,000 chunks ran with 143,000 stops and 370,000 passes in between, and
12,900 of them were dropped in the middle. 27,400 parts had rows without numbers, and 22,800 requests ended by that.
57,800 branches ran, and 11,800 of them won. If it leaves out a copy of a page, changes an entry, also one of a chunk
that has stopped, takes a wrong draft or a token without numbers, or doesn't copy the last row of a branch that won, on
purpose, the tokens differ. A changed bit in a message shows too: the rank refuses the message, or the pass or the
tokens differ. The ARM64 executable of an earlier version, which had no branches yet, gave the same under QEMU as the
x86-64 one in 40 other schedules of 1,000 requests.

`tests/drive_check.cpp` does the same with the main loop, `drive`, as a whole. `tests/drive_run` is a program around
the loop, and `tests/play` has the movers of four ranks. They get nothing but the words of the orders. A mover refuses
each order that `mover/README.md` forbids, and each read of an entry that has no memory, that nobody wrote, or that is
another text's. What a request should get is computed apart, one token at a time. The drafter is right always, never,
or anything in between. Some drafts are missing, and how sure it says it is may fit, be random, be the wrong way
round, or be no number at all. Requests come, end and are cancelled between `Draft`, `Run` and `Shorten`, and there is
too little memory.

In 800 schedules with 46,393 requests, each request got the tokens of the model, whatever the drafter said. 7,993 were
cancelled, and 10,005 were refused for want of memory. 643,796 drafts were checked, and 253,839 of them were right. The
drafter was asked 255,857 times. 9,771 of its answers didn't fit: then the loop goes on without drafts. 37 of these were
answers to something else, and then it ends. 46,375 passes had a branch, and 19,593 of the branches were taken. A slot
got 1.72 tokens in each pass in which it wrote. This was on 28 December 2026.

10,475 of the requests have to follow a schema. The test has its own reader for such texts, written from the meaning of
the schemas, and compares each mask with it, bit by bit. 2,469 of the answers were whole, 214 ended where the vocabulary
had no token to go on with, and all others were the beginning of a right text. 10,870 requests let only their likeliest
tokens come (`top_p`, `top_k` or `min_p`). For both kinds 25,992 rows drew again, and 171,809 were weighed.

An earlier run found a fault in the engine loop, in 1 of its schedules. If a request that others waited for was refused
because its picture had no memory, the others weren't begun again, and the engine stopped. So in every sixteenth schedule
all prompts have pictures now, and few of these fit. Of 480 such schedules, the loop from before stopped in 2, and the one
of today in none.

The loop sends orders that need no answer [in one message with the next one](docs/engine.md#several-orders-in-one-message). In the
800 schedules above there were 291,071 such messages, the longest with 52 orders.

The proof that every pass has its pictures found two more faults of this loop. No schedule had shown them:

- A request had its first token from a checkpoint, and then the checkpoint was gone. It could be told to wait for another request,
  but one with its first token can't begin anew. So its pictures were never sent, and the engine stopped at its next pass.
- A request was cancelled after its pictures were placed and before its first pass. Its slot kept them until another request got it,
  and with them their memory.

The test also breaks something on purpose, once in a schedule, and has to notice it. Each kind had the same 240 schedules
of 40 requests. In some of them there was nothing of that kind to break.

| What goes wrong in a mover | How often | Noticed | How |
|---|---|---|---|
| A page isn't copied before a slot writes to it | 126 | 126 | a mover refuses to read what nobody wrote there |
| An entry in a slot's pages changes | 202 | 198 | another state 196 times, twice a mover refuses |
| A slot gets the rows of another checkpoint | 36 | 36 | another state |
| A slot that starts over keeps what it had in its window | 194 | 185 | another state |
| Two answers of a pass are swapped | 88 | 87 | wrong tokens 49 times, 33 times an answer that can't be, 5 times a request fails |
| A bit of an order changes on its way to a rank | 202 | 196 | a mover refuses it 172 times, 24 times another state |
| An answer agrees with a wrong draft | 183 | 182 | wrong tokens 126 times, 56 times an answer that can't be |
| One rank doesn't take back what a wrong draft left | 191 | 178 | another state |
| A slot doesn't get the rows of a branch that was taken | 72 | 69 | a mover refuses to read what nobody wrote there |
| The mover says that a token may come which the schema refuses | 93 | 93 | the request fails, and the token doesn't go out |
| The mover says that a token is likely enough and it isn't | 162 | 133 | wrong tokens |
| A picture's rows change | 58 | 51 | another state 40 times, once a mover refuses, 10 times another answer |
| A chunk with a picture runs as one without | 7 | 7 | the rows aren't those that the request would have had alone |

"Another state" means that what the ranks say about a token shows it, also if the token itself is right. The other 73
faults changed nothing that anybody got. 45 left nothing to compare. Either no request got all its tokens from that
slot, because it was cancelled or had a row without numbers. Or the damage was gone before anything used it: the slot
started over, or a checkpoint replaced its window. 26 were about a draft, a row or a branch that the ranks took back
anyway. And twice the grammar or the filter had the last word, and the token was the right one again.

This table is from 28 December 2026, with the finished loop of v0.20.2. An older test had missed two faults: a changed
bit made a branch read the entries of an older draft. The movers looked only at whether a branch's own pages were whole.
Since 26 December they have to say the same as the pages of the slot that it left.

`tests/links_check.cpp` starts four ranks as processes that talk over loopback, and tries to get them to disagree. It
halts or kills one, asks one too late or for something else, cuts a link or puts garbage into it, or lets a stranger come
first, with garbage, with silence, or with the greeting of another job, build or rank. In 550 clusters with 3,800 rounds, no
two ranks had different results, none said yes if one had voted no, and none started with a wrong one. A rank that was
killed was noticed within 9 ms, and a computer that was gone after 10.8 s. On a busy computer, 521 of 79,000 answers came
after their deadline, the latest by 0.25 s.

`tests/crew_check.cpp` runs the state machines of 2 to 4 ranks against each other. Ranks have too little memory, orders
come too early or are wrong, and movers break. In 20,000 runs with 384,000 orders, a third of them a `Map`, the movers of
all ranks got the same orders, but for those of a `Map` without memory.

- With bugs put in, one at a time, to see if the proofs refuse them. A bug counts as refused if a contract or a proof
  fails because of it, and not if the proofs only miss the name of a step that the bug took away. Until 26 December such bugs
  were counted too in twelve packages. There, 50 of 562 were refused only for a name. They are written anew, so that the steps
  keep their names, and all are refused:

| Part | Refused | The others |
| :--- | :--- | :--- |
| `pool` | 56 of 56 | |
| `kinds` | 60 of 60 | |
| `admit` | 97 of 97 | |
| `resume` | 59 of 59 | |
| `begin` | 53 of 53 | |
| `slabs` | 28 of 28 | |
| `store` | 88 of 88 | |
| `accept` | 19 of 19 | |
| `serve` | 105 of 105 | |
| `order` | 3 of 4 | Those in `next_after`. The other one forgets how many short turns there were. Then the engine only reads less ahead, and `tests/order_diff.cpp` notices |
| `turn` | 48 of 48 | |
| `weave` | 27 of 27 | |
| `cut` | 73 of 73 | |
| `step` | 77 of 77 | |
| `share` | 32 of 32 | |
| `forwards` | 46 of 46 | |
| `drive` | 261 of 261 | Seven are about orders that wait: one is forgotten, or passes another, or a message goes out too early. One of these once got through, and now `next` promises more (`drive/specs/Queue.antt`, `drive/specs/Stops.antt`). Four take memory from pages that a copy still needs, five tell the mover of too many or too few rows after a pass with drafts, and three take the end of a prompt or a pass for something else. Seven are about what is on its way: the driver waits for another answer than comes, or sends an order that can't come there. Two begin a turn though no slot has a request. Seven let the driver and `stage` differ about which slabs have memory, or name the wrong ones in an order. Five ask for a first token, for drafts or for the experts, when `stage` or `shown` wouldn't allow it. Twenty-one refuse a right answer of the mover, or send an order whose right answer the driver wouldn't take. Seven do the same as the five for branches and pictures, and one has a request that can't get its pictures ask forever. Two put an order in the queue that may not wait. Five lose the line of a request that runs, and three take another request's line or another row for a pass. Four count the rows or slots of a turn wrongly. Nine get the rows of a mask wrong, forget one, or use the masks of another pass, and two let a new request change another one's. Two send a pass that begins or ends at a layer where none may. Six are about a pass with branches: `shown` doesn't hear of it, it goes out without them, a turn has none of them but waits for them, or the slot has not read its prompt yet, or has other rows to run again |
| `tree` | 33 of 33 | |
| `earns` | 19 of 19 | |
| `guesses` | 118 of 118 | Two of them were real. The comparison found one, and missed the other, since it left out the same step as the port |
| `pipes` | 14 of 14 | |
| `lead` | 29 of 29 | |
| `stage` | 89 of 89 | |
| `orders` | 73 of 73 | One got through at first: `take` could ask for more bytes when none were missing. Its contract refuses that now |
| `gates` | 12 of 12 | Includes refusing every gate with a score per channel |
| `engram` | 29 of 29 | |
| `reads` | 51 of 51 | |
| `calls` | 34 of 34 | |
| `stops` | 20 of 20 | |
| `answers` | 50 of 50 | |
| `desk` | 75 of 75 | |
| `job` | 38 of 38 | |
| `intake` | 87 of 87 | |
| `errands` | 23 of 23 | |
| `clerk` | 22 of 22 | |
| `door` | 33 of 33 | One got through at first: with all places taken, the program would still have waited for new clients, and never rested. The contract says now which files it waits for |
| `seat` | 45 of 45 | |
| `talks` | 21 of 21 | |
| `links` | 76 of 76 | |
| `cards` | 42 of 42 | |
| `crew` | 45 of 45 | |
| `settings` | 15 of 15 | One got through at first: `--map none` could have been read as a file of that name. The contract says now that it means no file |
| `rounds` | 66 of 66 | |
| `pace` | 30 of 30 | |
| `replies` | 37 of 37 | |
| `images` | 54 of 54 | |
| `gallery` | 37 of 37 | |
| `gauges` | 27 of 27 | |
| `digest` | 24 of 24 | |
| `tokens` | 66 of 66 | |
| `chat` | 26 of 26 | |
| `shelf` | 30 of 30 | |
| `label` | 26 of 26 | |
| `recall` | 46 of 46 | |
| `lists` | 26 of 26 | |
| `copies` | 28 of 28 | |
| `shares` | 26 of 26 | |
| `chances` | 18 of 18 | |
| `habits` | 22 of 22 | One got through at first, and changes no result: it only counted drafts as right that no pass had. Another one is in its place |
| `alone` | 38 of 38 | |
| `drafts` | 37 of 37 | |
| `edits` | 56 of 56 | |
| `misses` | 18 of 18 | |
| `json` | 24 of 24 | |
| `decimal` | 90 of 90 | |
| `http` | 39 of 39 | |
| `responses` | 42 of 42 | |
| `respond` | 43 of 43 | |
| `together` | 8 of 8 | |
| `ask` | 78 of 78 | |
| `wire` | 63 of 63 | |
| `schema` | 45 of 45 | |
| `grammar` | 47 of 47 | |
| `fields` | 47 of 47 | |
| `masks` | 66 of 66 | |
| `sieve` | 18 of 18 | |
| `redraw` | 30 of 30 | |
| `shown` | 30 of 30 | |
| `looks` | 40 of 40 | |
| `ranks` | 60 of 60 | |
| `forms` | 24 of 24 | |
| `limbs` | 24 of 24 | |
| `branch` | 30 of 30 | |
| `routes` | 19 of 19 | |
| `guess` | 42 of 42 | |
| `kernels` | 6 of 7 | One, which does no harm: a page that is copied to itself. That condition is gone now |

- `mover-ring` and ds41-fast's ring, on a [stand-in](tests/trace/verbs) for libibverbs that connects four processes and
  delivers writes in any order that RDMA allows. 60 rings with ranks of both, 40 with the port's only and 10 with
  ds41-fast's only did 1,130 operations for the GPU and 614 exchanges between CPUs. Each result was the one that plain
  arithmetic gives. In 12 more scripts both posted the same 19,974 writes and calls. In 90 rings one call failed in one
  rank, or its cable was pulled. In 82 of them all four ranks stopped, and in 8 the rank could do without that call, as
  ds41-fast's does.
- `mover-disk` and ds41-fast's readers, on a [stand-in](tests/trace/disk) for the kernel. They made the same 124,128
  calls in 100 scripts, with the same bytes and files. In 200 more scripts, with 228,375 calls, a call or a read failed
  in 159. Again there was no difference, but for 22 that failed while the reader started only the results were compared.
- 196 bugs that were put into `mover-ring`, `mover-disk` and `mover`, one at a time. The checks find all 36 in
  `mover-disk`, 74 of 75 in `mover-ring` and 83 of 85 in `mover`, where [the other
  three](mover/README.md#with-bugs-put-in) change nothing. Ten of those in `mover-ring` got through until there was a
  check for them. One of them gave a wrong result if a rank reads its slot late.
- 60 more in `mover-kinds` and in what the mover does with it. All are found: 44 by the comparison with the original's
  functions, and 16 by the unit tests or by a run on two kinds of memory in which calls fail
  ([list](tests/mutants/mover-sorted)).
- How lanes, blocks, kernels, the CPU and the network card hand data over, against NVIDIA's memory model:
  [tests/litmus](tests/litmus) has each pattern of ds41-fast and of our kernels as a small test, and two model checkers
  say if the reader can miss the data. Ours are sound. Three of the original's weren't, and v0.16.0 fixed them
  ([8 to 10](https://github.com/christopherowen/ds41-fast-rattle/blob/8587ab80df9f32db041a06359d403af69117fab4/docs/ds41-fast-bugs.md#8-the-last-block-may-miss-what-the-others-wrote)).
- The arithmetic of 28 of those kernels, on a stand-in for the GPU where each lane is a thread of the CPU: it gives what the
  references in `kernels` say. [That comparison](#the-kernels-on-a-gpu) came later.
- Each ported kernel against the C++ one, by running the PTX of both on the CPU: [tests/ptx](tests/ptx). Both write the same
  bytes, also where the assembler is free to round a sum in one of two ways. In the Rust one, a flag or a
  barrier orders any two accesses that could race. It orders memory at least as strictly as the C++, and waits for the kernel
  before it where the C++ does.

- The ARM64 executables under a kernel that Sparks run, 7.0.0-1019-nvidia-64k with its pages of 64 KiB, in an
  emulated computer: small programs, `passes`, and `serve_run` with 16 recorded schedules, half of them as rank 0 and half
  as another rank. Each gave the same as on x86-64.

- `tests/ranks_check.py` runs four ranks as processes and plays their movers. In 300 clusters one of them was killed, was
  too slow or silent, or had other settings, another build, network cards that don't work, or too little memory. All
  movers got the same orders, rank 0 named the one that failed, and no process was left over. The same went for 100 more
  where some are connected by cables instead of a switch, and for 25 where ranks 1 to 3 were the ARM64 program in QEMU.
- `tests/whole.py` starts the whole engine with `launch/start.sh` and is its client over HTTP. The movers are stand-ins
  that compute a toy model. Conversations, streams, stop texts, seeds, prompts that begin alike, clients that go away,
  bad requests, calls of tools, answers that follow a schema, killed processes and ordinary stops. The marks have the numbers of DeepSeek's
  `tokenizer.json`, and in two tests numbers that no file has. Each answer is the text that the toy gives when it is
  computed one token at a time. On x86-64, with `strace` and the engine b5843578… from 3c2b1f1a, 28 of its 29 tests passed. It
  left out `test_a_rank_0_without_a_cpu`, which needs a slow engine, see below. In the end it names those that it left out.
  One test has the slots and the memory that `start.sh` chooses. The others have less, so that both run out.
  With the engine 3a969841… from 31981429, 32 of 33 passed in the same way. Since rank 0 reads requests on threads, all 42 did.
  In one of them, huge requests come beside a stream and small ones, which all go on. An engine without the threads fails that one.
  - Two of these tests hold rank 0 for 30 ms before each `ppoll`, so that the movers' next answer is always there already.
    Five streams run. With the repair, another client had its first word after one pass, 4 times of 4, and rank 0 heard the
    word to stop before its second order. Without it, the client waited for 353 passes or got nothing within a minute, and the
    stop came 3 to 11 seconds later than it should. `engine/src/look.rt` has a value that only the look at the clients makes
    and that each order uses up, so the compiler refuses a loop that skips the clients.
- The same test with the ARM64 engine on all four ranks (sha256 58ee65ca…, made from 34de140), in QEMU's user mode: 15
  of 18 tests passed. That was on a busy computer.
  - After twelve clients had left, the next one got a reset or an error instead of its answer. That came in the full
    run, and in 7 of 37 runs of this test alone, only while other runs were going too. Rank 0 had prepared one long
    request for more than 30 seconds without looking at its sockets, because it got almost no CPU. After that,
    `links::wait::ready` didn't look either, since its deadline was over. So rank 0 called ranks late whose answers it
    hadn't read, or it sent away clients whose requests it hadn't read. Two runs have a trace of rank 0's system calls
    that shows it, one of each kind.
  - Once, an ordinary stop ended with an error: rank 0 found all ranks late, also itself. An order has only 3 seconds
    then. The same gap is the likely cause: a rank 0 that is held for 5 seconds right after the last order ends like
    that each time (4 of 4, x86-64).
  - 361b1e2 closes the gap only if `ready` still gets to look. Since ff84b21 it always does. The runs below show the
    difference.
  - A client whose request rank 0 hadn't read yet got a reset when a mover was killed. The test was wrong there: it now
    waits until the request is read.
- Three tests bring rank 0 to that gap on purpose. "Before" is a program without ff84b21, "after" one with it. No look
  was skipped in any run after it.

  | Rank 0 | Program | Before | After |
  |---|---|---|---|
  | is held for 35 seconds in a turn, while three answers are on their way | x86-64 | 4 of 4 failed | 6 of 6 passed |
  | is held for 5 seconds right after the last order | x86-64 | 4 of 4 failed | 6 of 6 passed |
  | gets hardly any CPU until an answer has lain there for 35 seconds | ARM64 in QEMU | 2 of 2 failed | 3 of 3 passed |

  - The program after it is ea193583… for x86-64 and 39c5199d… for ARM64. With the latter, the tests with a stop while
    requests are open and with a killed mover also passed, 3 times of 3 each. The other tests haven't run with it.
  - The two holds are tests of their own, which need strace and an engine that runs natively. As such they passed once
    with 684645f8… and failed once with the program before. The third one needs an engine that is emulated.
  - An easier hold of 35 seconds, without a slower `sendto`, failed 1 of 6 times before ff84b21: the 20 microseconds
    that `ready` may wait were rarely over. A test that starved rank 0 without waiting for an answer passed 3 times of 3
    before it, so it was no good and is gone.
- The ARM64 engine 4a15a543… (from 075bdf06) ran in an emulated computer with a kernel of the Sparks, 7.0.0-1019-nvidia-64k, and
  its pages of 64 KiB. The movers were toys. These tests of `tests/whole.py` ran there:

  | Test | Passed | Failed | Cut off |
  |---|---|---|---|
  | A start, a stream and a stop | 36 | 1 | 7 |
  | Rank 0 gets hardly any CPU, until an answer has lain there for 35 seconds | 11 | 0 | 9 |
  | Rank 0 is held for 35 seconds in a turn, and for 5 seconds after the last order | 1 each | 0 | 0 |
  | Long prompts that begin alike, with `Replay` and `Ahead` | 1 | 0 | 0 |
  | The commands of `docs/running.md` for these, with DeepSeek's tokenizer | 1 | 0 | 0 |

  - "Cut off" is a test that was running when the emulated computer broke or hung, or when we ended it. Two of the 11 passes
    were with kernel 6.8.0-163-generic-64k.
  - There is no `strace` for ARM64 there. A small program of our own held rank 0 instead. With it, the x86-64 engine from
    before ff84b21 fails both tests, and that one passes them.
  - **The emulated computer lost memory.** Three times its process 1 died, and the kernel stopped. In the one of these that
    shows more, two sleeping programs woke up with zeros in their memory. Small programs that only fill pages, sleep and look
    again found the same, while the engine started and stopped beside them. All pages but one were zeros throughout:

    | Emulated processor, all with `kho=off` as on the Sparks | Minutes | Pages lost |
    |---|---|---|
    | QEMU's `max` | 11, and 11 | 162, and 237 |
    | `max`, but the kernel may not use `MOPS` | 32 | none |
    | `neoverse-n2`, which has no `MOPS` | 33, and 31 | none |

    So it is very likely how QEMU 8.2.2 does `MOPS`, the instructions that copy and fill memory. A Spark's processors don't
    have them. Since then the emulated computer is a `neoverse-n2`. Without `kho=off`, `max` lost 12 pages in 8 minutes.
  - **Two tries hung**, both with `max`. Of one we know that the whole computer stood still, also a program of ours that only
    watches. The other is very likely the same, but its logs were lost.
  - **One stop failed**, with `max` and without `MOPS`. The stream before it was right, and no memory was lost. The text of the
    failure is gone. A likely reason is the last order, which had only 3 seconds then. In that minute the watcher itself
    stood still for 12. Movers that need 5 seconds for it make the same stop fail natively. It has more time now, see below.
  - Natively, the test with hardly any CPU ran 200 times in a row without a failure (x86-64, f3d18334…). There rank 0 was
    starved for 30 seconds, and no answer lay there for 35, since it looks whenever it runs.
- The ARM64 engine d6003fcb…, from 3c2b1f1a and with all proofs, ran in the same emulated computer, a `neoverse-n2`. There a
  start, a stream and a stop passed, also with the slots and the memory that `start.sh` chooses, and so did a rank 0 with
  hardly any CPU. With DeepSeek's `tokenizer.json` it was ready after 2,253 seconds, since that computer is slow. It answered
  all that `tests/digests/first.py ask` asks, and stopped with 0 on all ranks. Each of these ran once.
  - An engine before it, eac73b8c…, failed that stop. It freed the vocabulary before the last order, which took more than 13
    seconds there, and so rank 3 was late. Now it gives the last order first, and leaves the freeing to Linux. No test and no
    contract would notice if somebody changed that order again.
- The ARM64 engine 60cb666d…, with threads for the requests, has all proofs, and the backend compiles each of its functions. In
  QEMU's user mode a huge request took 48 seconds. Beside it a stream stood still for 0.17 s at most, and 173 small requests got their
  answers. On a Spark it hasn't run yet. With rank 0 halted for a second after each 20 ms while long requests came, no answer of
  another rank lay in its sockets for more than a second in 12 minutes. Before, one lay there for 35.
  - Of the 42 whole-engine tests, 33 passed there. Eight were left out, since they need `strace` or the program for pictures.
  - The one for the memory failed: rank 0 grew by 42 KiB with each request. That was QEMU. A small C program that starts and ends
    4,000 threads grew by 40 KiB for each of them there, and natively by nothing. So the test is left out in user mode now.
  - In the emulated computer with the Sparks' kernel and its pages of 64 KiB, that test passed: rank 0 had 39,808 KiB after 768
    requests and 39,872 after 1,024. The other ranks had 4,864 to 4,928 after both.
- The ARM64 engine afc46e67…, from eeba8b50 and with all proofs, ran the same 42 tests in QEMU's user mode. 32 passed. Nine were
  left out, for `strace`, for the program for pictures, or since they need real time or QEMU's own memory.
  - **One failed, and it was the engine's fault.** A mover was killed while a thread still read a client's request. The other
    clients got an error, but this one's connection closed without a word. It has been possible since threads read requests, and
    is likely only where reading takes long: in an emulator, or with a request of many megabytes. Now such a client gets the error
    too, and so does one whose pictures aren't there yet. A test kills a mover while huge requests are read. The engine from before
    fails it on x86-64 too.
- The ARM64 engine 5f0256fa…, from a9dc0637 and with all proofs, is the first one from the
  [better backend](docs/port.md#what-rattle-and-its-arm64-backend-still-lack-for-this), which needs about a third fewer
  instructions. Of the 43 tests, 34 passed in QEMU's user mode and none failed. The same nine were left out. It hasn't run on a
  Spark yet, and neither has any other program with that backend's new way to reach a function's locals. The same goes for
  1c90b3ae…, from b85cc551, which leaves the connections alone when nothing happens.
- The ARM64 engine b43f4de3…, from 06aee59c and with all proofs, comes from a backend whose calls are shorter. It needs a fifth
  fewer instructions than 1c90b3ae…. In QEMU's user mode 34 of the 41 tests that this can run passed, and none failed. The other
  seven were left out for the same reasons. It hasn't run on a Spark.
- The ARM64 engine 28868565…, from 9ae39c41 and with all proofs, comes from a backend that copies and fills longer pieces 64
  bytes a turn. The GPUs wait for 6 to 17 % fewer instructions of rank 0. The same 34 tests of 41 passed in QEMU's user mode, and
  none failed. It hasn't run on a Spark.
- The ARM64 engine bce4aa0e…, from the same source and with all proofs, is the first one whose functions are inlined before the
  backend compiles it. The GPUs wait for half as many instructions of rank 0. It gave the clients of 69 requests the same as the
  x86-64 engine, among them JSON, schemas, results of tools and answers of the model that nest as deep as the engine takes them, and
  one level deeper. The same 34 tests of 41 passed in QEMU's user mode, and none failed. It hasn't run on a Spark.
- The ARM64 engine d537b600…, from the same source and with all proofs, comes from a backend that doesn't test an address for its
  alignment where MIR says it, and that writes with `str` what MIR stores plainly. The GPUs wait for a tenth fewer instructions of rank
  0. The same 34 tests of 41 passed in QEMU's user mode, and none failed. It hasn't run on a Spark.
- The ARM64 engine 8d2a3a61…, from the same source and with all proofs, is the first one whose passes keep variables in locals. The
  GPUs wait for 4 to 8 % fewer instructions of rank 0, and it reads DeepSeek's tokenizer with a sixth fewer. It gave the clients of
  the 69 requests that nest deep the same as the x86-64 engine. The same 34 tests of 41 passed in QEMU's user mode, and none failed.
  It hasn't run on a Spark.
- The ARM64 engine 1c3f2afc…, from the same source and with all proofs, comes from a backend that computes a value where it's read, if
  that's right after, and doesn't store it. The GPUs wait for 8 to 12 % fewer instructions of rank 0. It gave the clients of the 69
  requests that nest deep the same as the x86-64 engine. The same 34 tests of 41 passed in QEMU's user mode, and none failed. It
  hasn't run on a Spark.
- The ARM64 engine 809085f9…, from the same source and with all proofs, comes from a backend that compares and jumps without a 0 or 1
  in between. The GPUs wait for 7 to 9 % fewer instructions of rank 0. It gave the clients of the 69 requests that nest deep the same
  as the x86-64 engine. The same 34 tests of 41 passed in QEMU's user mode, and none failed. It hasn't run on a Spark.
- The last order, in which a mover closes its network cards, has until 16 seconds after the word to stop, and the other
  ranks 8 seconds more than rank 0's own mover. Natively (5ec2dc44…, from c2bdad5b) all ends well if a mover needs 6 seconds
  for it, or if rank 0 is held for 5 or 18 seconds then, or the others for 5. If a mover needs 60, or the others are held for
  12, rank 0 says who was late, and nothing is left running. Nobody has measured how long a Spark needs.
- The engine's memory levels off. In 65,536 requests of 8 clients (x86-64, 71932f4e…, from e36bdabd), rank 0 had 5,860 KiB
  of its own after 8,192 of them, 5,972 after 40,960 and 5,976 in the end. The other ranks had 696 to 708 KiB all the time.
  The ARM64 engine 4a15a543… answered all 1,024 requests of the same test in the emulated computer, a `neoverse-n2`. An older
  one had left a client without its answer after 768. Pages have 64 KiB there: rank 0 had 14,912 KiB all the time, and the
  others 4,224 after 128 requests and 4,864 in the end, the same as after 896.
  With threads for the requests, rank 0 has 27 MB on x86-64, and 23 MB without them (1535dd08). Neither grew after the first 7,488
  of 19,968 requests.
- A rank 0 that does nothing for 100 seconds while an order is on its way goes on as if nothing had happened: all tokens
  were right, 6 times of 6. That also went well before 361b1e2, so it doesn't show what that commit is good for.
- `tests/both.py` starts the real engine with the real movers, four of each, with `launch/start.sh` on one x86-64 computer.
  In no other test do both meet. It is about the orders and their answers, and says nothing about the tokens.

  | | At a switch | In a ring of cables |
  |---|---|---|
  | A short prompt, one of 53 tokens, a stream, two at once that begin alike, the stop | passed | passed |
  | A prompt of 604 tokens, the same with more after it, and the same again: `Keep` and `Restore` | passed | passed |
  | A killed mover, `start.sh` right after it, and once more when all have ended | passed | passed |
  | Rank 1 has the pack of rank 2 | refused, as it should be | refused, as it should be |
  | Eleven of the longest answers at once, which take memory and give it back, and more checkpoints than there is room for: `Map`, `Unmap`, `Forget` | passed | passed |
  | Drafts, also wrong ones that are copied from the prompt: `Draft` and `Cut` | passed | passed |
  | A filter, a schema with a filter, and a schema whose token nobody can give: `Weigh` and `Redraw` | passed | passed |

  - All ran with the engine `9773a59e` and the mover `94d853ed`, the first digits of their SHA-256. No mover refused an
    order but the one with the wrong pack, and no answer was one that the engine didn't expect. Every rank got the
    orders of rank 0 and gave the same answers, or the test would have failed.
  - All orders that [go over the network cards too](docs/engine.md#orders-over-the-network-cards) did so, 215 at the
    switch and 198 in the ring, and each time both copies were the same. The three other movers got 340 of the 1,239
    copies over the cards first. On a computer that is so busy this is luck, and says nothing about a Spark.
  - The real mover hasn't had `Replay` and `Ahead` from the engine, see below, nor `Branch`, `Join`, `Follow` and `Experts`.
  - Real are both programs, `start.sh`, `stop.sh`, the pipes and sockets, all limits of the engine, and SparkNet's library
    with a map of the cables. The driver, the network cards and the disk are the stand-ins of `tests/trace`. The packs and
    the Engram's tables have the right form and made-up numbers.
  - Of the kernels only those run that wait for the ring or signal to it, with the sums that they do meanwhile, and an
    interpreter runs them. For the kernels that multiply, and for the drafter's, `tests/trace/sends.cpp` sends what happens
    to lie there. The others don't run at all.
  - Seven of the ring's kernels ask the cache for the next weights while they wait. That part is left out here, since the
    interpreter takes most of its time for it: `wait_for_peers_and_fetch`, `wait_for_quarters_and_fetch`,
    `wait_for_four_waves_and_fetch`, `wait_for_four_waves_early_and_fetch`, `wait_for_two_waves_and_fetch`,
    `wait_for_two_waves_early_and_fetch` and `wait_for_two_waves_then_early_and_fetch`. So their waiting has been here, as
    far as a pass launched them, but not their fetching.
  - So nothing chooses a token, and each one is number 0. A wrong number in an order shows only if the mover refuses it.
    With a filter the CPU of rank 0 looks at the logits itself. All are 0 here, so of the tokens that a schema allows the
    first one comes, and the answer is whole.
  - The drafter's tokens are 0 too, and so are its chances. Alone, a greedy request has all its drafts checked, whatever
    their chances are, as in ds41-fast. Of two slots none is checked: two zeros count as a chance of 0.00004, and a row
    isn't worth its time below 0.05 at the least. That rule is the original's too. Copies from the prompt count as 0.99
    for each token, so they are checked there as well, and those in this test are wrong.
  - The movers' clock goes ten times slower, and five times in a ring of cables, or the ring would give up on kernels
    that are interpreted. So no time here says anything about a Spark. After a kill the other movers were killed too, 20
    seconds later, since they still waited. The ring gives up when nothing has come for 5 seconds of its own clock. How
    long that takes on a Spark wasn't measured.
  - A pass with 604 rows took 9 seconds at the switch and 11 in the ring. The engine waits 60 for an order, so
    much longer prompts don't fit into this test. It never has `Replay` and `Ahead` for that reason: like ds41-fast, the
    engine runs rows of another slot again only for prompts of 5,228 tokens or more, with 2,688 that are the same.
    `tests/whole.py` has these two with its toys, with the least prompt, the least that is the same, and one token less of
    that. `docs/running.md` says how to see them on four Sparks.
  - On a computer that is too busy the test fails, and that says nothing: a pass takes more than the 60 seconds then, or
    the 10 that the engine has for `/health_generate`.
- `tests/launch.py` runs `launch/start.sh` and `launch/stop.sh` for four made-up computers: wrong settings, files that
  differ, programs that end at once or never, and ranks that stop each other at the same moment.

None of these ran on a DGX Spark. The processor was emulated in each, and the drivers and cards were stand-ins. What a trace of
calls can't show is which numbers the kernels then make of them. [Four Sparks](#on-four-sparks) showed that.

## Building

You need x86-64 Linux, Bazel, and [Rattle built from source](https://github.com/anthropics/rattle/blob/main/rattle/README.md#building-from-source)
at the commit in `upstreams.json`, in a folder `rattle` beside this one. Building Rattle takes hours, once.

```sh
bazel build //plan //order //pool //admit //resume //store //accept //serve //turn //weave //cut //step //share //lead //begin //forwards //stage //drive //orders //cards //reads //rounds //engram //wire //digest //shelf //label //recall //pace //images //gallery //json //decimal //http //ask //links //crew //pipes //ranks //settings //slabs //tokens //lists //chat //calls //stops //answers //replies //gauges //job //responses //respond //intake //errands //talks //seat //desk //clerk //door //engine //schema //grammar //masks //forms //passes //looks //shown //gates //together //copies //shares //chances //habits //misses //drafts //alone //tree //earns //routes //branch //limbs //guess //guesses //vocabulary //fields //edits //sieve //redraw //kinds   # checks every proof
python3 tests/mutants.py pool                                          # puts bugs in, and expects the proofs to fail
```

The comparisons with the C++ are `tests/*_diff.*`, `tests/serve_check.cpp` and `tests/links_check.cpp`. Each says at its top how to build and run it. `tests/rust_diff.sh`
does both for some of those with the server, `tests/*_diff.rs`. `tests/compare_all.py` does it for all, and says which program each one ran.

For ARM64, take `rattle/ports/arm64` from rattle-arm64 at its commit in `upstreams.json`. This also needs Python 3:

```sh
./retarget.sh ../rattle/rattle ../for-arm64/rattle     # about 15 minutes, once
./merge.sh ../rattle/rattle ../arm64-theories
RATTLE=../for-arm64/rattle THEORIES=../arm64-theories tools/arm64.sh passes passes-arm64      # or tests/serve_run
```

The kernels build on a Spark, with CUDA 13.5 (`nvcc` 13.5.79 was used), LLVM 21 and Lean 4.33.1. `kernels/core/Cargo.toml` says where cuda-oxide goes. [docs/kernels.md](docs/kernels.md) says how to port one.

```sh
(cd kernels/core && cargo oxide build --arch sm_121a)
```

## Licence

MIT, as ds41-fast is: see `LICENSE`. The files in `passes` that say `Apache-2.0` come from Rattle's own programs, with
changes that each file names, and are under `licenses/Apache-2.0.txt`.
