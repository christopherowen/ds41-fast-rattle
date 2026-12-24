# The engine

This is the plan of the program that ties the proved parts together. What isn't there yet is marked so.

## Processes

Each rank runs two processes, and rank 0 a third one.

| Process | Language | What it does |
| :--- | :--- | :--- |
| `engine` | Rattle | Rank 0 serves HTTP and decides everything. The others pass on what rank 0 says. It has one thread, and only `ppoll` waits |
| `mover` | Rust | Drives the GPU, the ring and the disk ([mover/README.md](../mover/README.md)) |
| `pictures`, on rank 0 | Rust | Reads the pixels of images |

They talk through pipes. A small script starts them and connects the pipes. If one of them ends, the others see the end
of a pipe and end too. Then the script starts all ranks again. Nothing of the GPU's memory outlives its mover, so all
prompts begin anew after that.

## One order at a time

Rank 0 decides, and says it as an order (`orders`). It sends every other rank the very words that it gives its own mover.
So all four movers get the same orders in the same sequence, but for the first one, `Load`, which names the rank and its
pack. No rank decides anything that another one could decide differently. In ds41-fast each rank keeps tables of its own
and decides alike, and much of its protocol checks that they still agree.

- Rank 0 writes the order to the links and to its own mover, and goes on serving HTTP.
- Its own mover can't end a pass before the others take part in it. So once that answers, rank 0 waits for the others'
  answers, with a deadline.
- The next order goes out only after all have answered this one. If any says `Failed`, or is silent, the engine ends.
- Before a rank gives a `Map` to its mover, it looks how much memory is available (`/proc/meminfo`). If less than the
  floor would be left, it says `Full` itself, and its mover never hears of the order.
- `Full` from any rank counts as `Full` for all. Then rank 0 sends an `Unmap` for the same slabs. A rank that said `Full`
  has nothing to give back, so it answers that one itself too: the mover takes an `Unmap` only for slabs that it mapped.
- The answers of the other ranks have no tokens, since only rank 0 has the last word on them. They say how much memory
  is available there.

`crew` has this. Its contract: what the movers of any two ranks were given is the same, up to the last order that one of
them hasn't got yet, but for `Load`, and for each `Map` that one of them had no memory for, with its `Unmap`. After those two
all ranks have the same slabs again. It also proves that nothing goes out before all have answered, and that while rank 0
waits, there is somebody whose answer is missing.

## What an engine knows

`drive` is a machine without any system calls. It gets events, and gives orders and what the requests get. It is written
for plain text. Drafts, branches, grammars and images aren't in it yet.

| Event | From | What may come of it |
| :--- | :--- | :--- |
| A request, already read and turned into tokens | `desk` | It is queued, or refused |
| A request isn't wanted any more | `desk` | Its slot ends after the pass that runs now |
| An answer | the movers | Tokens for requests, and the next order |
| Time, and how long the streams can wait | `desk` | The next piece is shorter |

Between two orders it does these things, in this order:

1. Ends requests that were cancelled. Their slots are parked, or start over (`serve::cancel`).
2. Admits requests from the queue, first come first served. `begin` says what each can start from, `serve::submit` picks
   the first choice that fits, and `slabs` which memory has to be there. The orders that follow from it are queued.
3. Sends what is queued: `Unmap` and `Map`, `Forget`, `Reset`, `Restore`, `Replay`, `Cut`, `Keep`, `Sample`, `Ahead`.
4. Otherwise asks `step` what runs. If that is a pass with slots that write, `Draft` comes first. `drafts` says how many
   each slot gets, and which of them are verified. Then comes `Run`, with the message that `lead` writes, and after it
   `Cut` or `Join`.

If nothing is queued and nobody runs, it gives memory back (`slabs`), and waits for the next event.

A turn of `step` can need several passes, since the mover computes long and short parts differently, and prompts apart
from slots that write. `forwards` splits it, and puts the answers together again. Each part is in exactly one pass, and
the passes one after another do what one pass with all parts would do. That is proved (`turn-ran`).

`stage` mirrors what the mover has. Each order goes through it first. If the mover wouldn't take the order, the engine
ends and says so, before any rank has begun it.

`serve` proves that the tokens of each request are those that the model gives one at a time, if the GPU does what a pass
says. So `drive` has to show four things, and these are its contract:

- Each order that it gives is one that the mover takes in its state. `specs` has that state: which slabs are mapped, which
  slots have open drafts or branches, how long each slot is, and which checkpoints there are.
- The rows, tokens and pages of a `Run` are exactly the parts of the pass that `serve` planned, and the answer to it gives
  each part its own tokens.
- Copies of pages go out with the first pass after the change that needs them, before anything writes there. The mover
  makes them one after another, so one may read what another has written.
- It never waits for an event that can't come: while any request is left, there is an order on its way.

## What a request begins with

`begin` holds what the engine remembers of each slot beside its text and pages: its checkpoints, what is known of the
kernels that computed its entries (`resume::known_after`), its images and its salt. For a prompt it lists the choices, the
best first. (Written, and its proofs are open.)

| Choice | From | Orders before the first pass |
| :--- | :--- | :--- |
| The whole prompt is there | A parked slot with a checkpoint at the prompt's end | `Restore`, then `Sample` instead of a pass |
| Its start is there, up to a checkpoint | The same, if `resume::go_on` allows it | A new slot that shares the pages: `Reset`, `Restore`. Or the parked slot itself: `Restore` |
| Its start is there, without a checkpoint | A parked slot, or one that runs (`resume::plan`, `resume::donor`) | `Reset`, `Replay` |
| It will be there soon | A slot that runs | It waits (`turn::Hold`), and then begins anew |
| Nothing | | `Reset` |

A checkpoint is made where the prompt ends, before the first token is run, and where a request ends. `Keep` copies it.
`Forget` goes out when its slot is evicted or starts over. A new use of a parked slot makes it the last one to be evicted.

Off by default in ds41-fast, and not in the engine: the KV files (`shelf`, `recall`) and Layer-20 checkpoints (`store`).
Both are ported, and `begin` is where they would come in.

## The memory of the pages

The device maps memory behind whole slabs of pages. `pool` gives out only pages that have some: a page of another slab is
never free, and in no table. So whatever happens to a `Map`, no request has a page that it can't use.

- The engine begins without memory (`Stepper::bare`). `slabs` says which slabs to `Map` at the start (`first`).
- Before a request is admitted, `Stepper::engine().lacks` says how many pages more need memory for the first of its
  choices that is possible, and `slabs::wanted` which slabs to `Map` for that: the lowest, and two to spare. Once all
  ranks have done it, each goes to `add_slab`, and the request to `submit`.
- After `Full` the engine says so to `slabs` and asks again. First it gets fewer slabs, without the two to spare. If that
  is refused too, there are none to ask for. Then the request goes to `submit` as it is. Parked slots are evicted for it
  if that makes room. If not even all of them would, it is refused, and waits until a request ends, or gets an error if
  none runs. `slabs` doesn't ask for as many again before some rank has more memory, or slabs were given back.
- Between two passes `slabs::spare` says which slabs may go: when no request runs, or too many are empty, but not within
  two seconds after some got memory. If a rank is short of memory, all empty ones go at once, but one stays. Each goes to
  `take_slab` first, and only then comes the `Unmap`, so none of its pages is given out in between.

A request gets all pages that it can come to need when it is admitted, so nothing that runs needs a slab later. But
requests may share pages, and one that starts over shares none. So there is always memory for all that the requests want
that run, as if they shared nothing: a request isn't admitted without, and `take_slab` refuses a slab that is needed for
it, or that has a page in any table. That a request which starts over has room is proved from this.

## The HTTP side

`desk` has the connections. For each one it holds how far its request is read (`http`), the request (`ask`), and while it
runs, the decoder of its tokens (`tokens`), the finder of calls (`calls`), the stop sequences (`stops`), the format of its
answer (`answers`), and the bytes that the socket hasn't taken yet. (Not written.)

- Sockets never block. A connection that doesn't take its bytes for too long is closed, and its request cancelled. How much
  may wait for one is limited.
- A connection that closes cancels its request. So does the end of its time.
- `pace` holds tokens back while a long prompt runs, and tells `drive` how long the streams can wait.
- Reading a request, building its grammar and its tokens takes long for a large one. While that goes on, no order goes out.
  So large bodies are read in pieces, between two events. How long a piece may take is measured, not proved.

Its contract: each connection gets exactly the bytes that `answers` gives for the tokens of its own request, in order, and
at most one answer for each request that it sent.

## Programs

- `engine` without a rank other than 0: `desk`, `drive`, `crew`, `links`, and the loop around `ppoll`.
- `engine` on ranks 1 to 3: `links` and `crew`. An order is checked with `orders::order_of`, passed on, and its answer sent
  back.

The settings come from the environment, as in ds41-fast, for those that aren't settled ([mover/README.md](../mover/README.md)).
All ranks compare theirs when they meet (`links::agree`).
