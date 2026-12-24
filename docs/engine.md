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
So all four movers get the same orders in the same sequence, but for two. The first one, `Load`, names the rank and its
pack. `Experts` is only for rank 0: it asks what the last pass has left there, and changes nothing. No rank decides
anything that another one could decide differently. In ds41-fast each rank keeps tables of its own and decides alike, and
much of its protocol checks that they still agree.

- Rank 0 writes the order to the links and to its own mover, and goes on serving HTTP.
- Its own mover can't end a pass before the others take part in it. If the GPU of any rank hangs, those of all others wait
  for it. So rank 0's own mover has a deadline, 60 s for a pass. Once that answers, the others have 30 s.
- The next order goes out only after all have answered this one. If any says `Failed`, or is silent, the engine ends.
  Without an order nobody can be late.
- Before a rank gives a `Map` to its mover, it looks how much memory is available (`/proc/meminfo`). If less than the
  floor would be left, it says `Full` itself, and its mover never hears of the order.
- `Full` from any rank counts as `Full` for all. Then rank 0 sends an `Unmap` for the same slabs. A rank that said `Full`
  has nothing to give back, so it answers that one itself too: the mover takes an `Unmap` only for slabs that it mapped.
- The answers of the other ranks have no tokens, since only rank 0 has the last word on them. They say how much memory
  is available there.

`crew` decides this. Its contract: what the movers of any two ranks were given is the same, up to the last order that one of
them hasn't got yet, but for `Load`, `Experts`, and each `Map` that one of them had no memory for, with its `Unmap`. After
those two all ranks have the same slabs again. `ranks` has the loops around it, `guide` for rank 0 and `follow` for the others. Their
contract is about the bytes in the pipe to a rank's mover: at every moment they are a front of the orders that `crew` gives
it. `pipes` has the calls for that.

A rank that has done `Stop` ends, perhaps before others have answered. So nobody listens to it any more, and its closed
socket isn't an error.

## How the ranks connect

The movers send their bytes by RDMA, but none of them opens a socket, and none decides whether the four fit together. Each
engine does the same in `ranks::ring`, after all movers have answered `Load`. Only rank 0 knows when that is, so it sends
the others an empty message then. All words of a message count here, also the first two.

```
let mut meeting = cards::Meeting::new(cpu, cables);     // DS41_PIN_CPU, as ds41-fast reads it
let mut order = cards::open(&net)?;                     // DS41_VERBS or DS41_SPARKNET_MAP. Nothing if these can't be right
loop {
    // Write `order` to the mover. `cards::front` finds the answer in the bytes from its pipe.
    // If the mover ends or is silent, `answer` is empty. The others have to hear of that too.
    let told = meeting.tell(answer);
    let all = links.gather(told, deadline)?;            // each rank tells as many words, whatever its mover said
    match meeting.hear(all) {
        Step::Give(next) => order = next,
        Step::Ready { messages } => break,              // from here on rank 0 gives the orders
        Step::Stop(troubles) => return,                 // the same list on all ranks
    }
}
```

| | The mover gets | It answers with | Then all ranks look |
| :--- | :--- | :--- | :--- |
| 1 | `Open`: which two network cards, and which address of theirs | `Opened`: its addresses, keys and sizes | that each says the rank that it is, that the slabs have the same layout, that all cut what they send at the same places, and that no two have the same address |
| 2 | `Connect`: what all four said | `Connected`: which ranks it can exchange messages with | whether every rank can with every other one. Else none uses messages |
| 3 | `Start`: whether there are messages, and the CPU of its main thread | `Started`, once it has heard from all others over the ring | nothing more |

If cables connect the ranks in a ring, without a switch, the order `OpenCables` takes the place of `Open`. It names a file
that says which card leads where, and the answer has 207 words in place of 105: the library SparkNet, which knows the way
around the ring, tells the others some things of its own. All else is the same.

All ranks hear the same words and decide by the same function, `hears` in `cards/specs`. So they are always at the same step,
and if one can't go on, all stop, with the same reasons. `cards/proofs/Together.antt` has what follows from that.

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
ends and says so, before any rank has begun it. The same holds for orders that the mover would take although the result
would be wrong, such as a draft from a slot whose last drafts nobody has judged. Its comments name each of them.
`mover/src/bin/parts/stage.rs` gives random orders to both, and fails if the mover refuses one that `stage` takes.

These orders depend on others before them:

| Order | When |
| :--- | :--- |
| `Fork` | The slot has no open drafts. The next pass has the slot, with the drafts before each branch, and all rows of all branches. `Join` comes after it, or instead of it |
| `Experts` | After a pass of slots that write, of up to 64 rows, and before the next pass. Others may come between |
| `Follow` | After a `Draft` for one slot. Only `Map`, `Unmap`, `Experts` and another `Follow` may come between |
| The rest of a chunk that has stopped | It says the same of the chunk again. Meanwhile only passes of other slots that write run |

Orders for images and masks aren't there yet. `mover/README.md` has the numbers that are kept for them.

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

`begin` holds what the engine remembers of each slot beside its text and pages: its checkpoint, what is known of the
kernels that computed its entries (`resume::known_after`), and its salt. For a prompt it lists the choices, the best
first. `begin/specs/Mover.antt` has what the mover has of each slot, and `Fits` in `begin/specs/Lib.antt` says that this
is always what a slot with this text and salt has to have.

| Choice | From | Orders before the first pass |
| :--- | :--- | :--- |
| The whole prompt is there | A parked slot with a checkpoint at the prompt's end | `Restore`, then `Choose` instead of a pass. If that token doesn't end the request, it begins with this token too, as in the next rows |
| Its start is there, up to a checkpoint | The same, if `resume::go_on` allows it | A new slot that shares the pages: `Reset`, `Restore`. Or the parked slot itself: `Restore` |
| Its start is there, without a checkpoint | A parked slot, or one that runs (`resume::plan`, `resume::donor`) | `Reset`, `Replay` |
| It will be there soon | A slot that runs | It waits (`turn::Hold`), and then begins anew |
| Nothing | | `Reset` |

What `drive` calls, in this order:

1. For a new request, `Pasts::whole`. If it gives something, its orders and a `Choose` go out, and the token that comes
   back is the first of the answer.
2. `Pasts::ways`, then `Engine::submit_text` or `Engine::submit` with `starts` of them, and `Pasts::begins` with the
   choice that it got. For one whose wait is over, the same with `Engine::restart`.
3. Before a pass, `Pasts::firsts` has the most tokens that a slot's next chunk may add. After `Engine::plan`,
   `Pasts::rows` has the parts as the mover has to run them, with the rows that run again. After `Plan::take`,
   `Pasts::ran` has the orders that follow: a checkpoint is made where the prompt ends.
4. After requests have ended, for each of them in the order of the parts: if it ended with `Reason::Fault`,
   `Pasts::fault` with the `Pasts::family` of its slot. Then `Pasts::spoiled`, and `Engine::evict` for each slot that it
   gives. Then `Pasts::crowd` for the slot, and `Engine::evict` for each slot that this gives. In the end `Pasts::ended`
   once. It gives the `Forget` for all checkpoints that nobody can use any more. A cancelled request ends in the same
   way. `begin::limits` makes the limits from `DS41_PREFIX_CHAIN_MAX` and `DS41_PREFIX_CKPT_HOST_MIB`.

`DS41_PREFIX_CHAIN_MAX` is how many parked slots of one conversation there may be. Two slots belong to one conversation
only if one of them got its pages from the other while that one was parked, and that one hasn't been used since.
Requests that ran at the same time don't, even if they have the same pages. So more of these can stay parked than the
limit says. The C++ does the same on purpose.

If the first token that `whole` leads to isn't a number, the request ends without a slot. Then `Pasts::fault` with the
`family` of what `whole` gave, `Pasts::spoiled` with its evictions, and `Pasts::ended`.

All slots with entries in common have the same `family`. After a fault, the whole family is marked, and `ways` and
`whole` never lead to a marked slot. This is the clause `good`: whoever began with whose pages, the slot has no entry of
a request that had a fault, or of one whose entries that request had. A slot is good again when a request begins there
with nothing, or with pages of a good one.

If a request has images, the caller has to say `alone = false` to `ran` for chunks of up to 1024 rows. And it leaves
out each `Share` and `Adopt` after which so few rows are left. The original does that in `checkpoint_gate`.

Off by default in ds41-fast, and not in the engine: the KV files (`shelf`, `recall`) and Layer-20 checkpoints (`store`).
Both are ported, and `begin` is where they would come in. Then a record of a slot has to carry its `family`, and be
dropped with it after a fault. And a slot that begins with a record has to get the family of that.

## The memory of the pages

The pool only gives out pages that have memory. It begins with none, `add_slab` gives it the pages of one more slab after
a `Map`, and `take_slab` takes them back before an `Unmap`, if none of them is in use. So no pass can ever name a page
without memory, and a refused `Map` leaves no request behind with pages that it can't use.

`slabs` says when. If a request that waits needs more pages than there are, a `Map` comes before it is admitted. When any
rank refuses that, parked slots go, the oldest first. If that isn't enough, the request waits for those that run, and if
nobody runs, it is refused. Slabs without a page in use are given back when nothing runs, or when any rank has little memory
left. `drive` looks for those at most twice a second.

## The HTTP side

`desk` has the connections. For each one it holds how far its request is read (`http`), the request (`ask`), and while it
runs, the decoder of its tokens (`tokens`), the finder of calls (`calls`), the stop sequences (`stops`), the format of its
answer (`answers`), and the bytes that the socket hasn't taken yet. `door` makes the calls to the sockets.

- Sockets never block. A connection that doesn't take its bytes for too long is closed, and its request cancelled. How much
  may wait for one is limited.
- A connection that closes cancels its request. So does the end of its time.
- `pace` holds tokens back while a long prompt runs, and tells `drive` how long the streams can wait.
- Reading a request, building its grammar and its tokens takes long for a large one. While that goes on, no order goes out.
  So large bodies are read in pieces, between two events. How long a piece may take is measured, not proved.

Its contract: each connection gets exactly the bytes that `answers` gives for the tokens of its own request, in order, and
at most one answer for each request that it sent.

## Programs

- `engine` on all ranks: `ranks::start` until they have met, and `ranks::ring` after the first order, which is `Load`.
- `engine` on rank 0: `door`, `drive`, `ranks::guide`, and the loop around `ppoll` (`engine/src/lead.rt`). While an order
  runs, it serves the clients. When the answer comes, the next order goes out before the tokens do. It opens its port once
  the weights are there, the movers are connected and the kernels have run once. When its standard input ends, the clients
  have 5 s to get the rest of their answers. Then it says `Stop` to all ranks.
- `engine` on ranks 1 to 3: `links`, and the loop of `ranks::follow`. An order is checked with `orders::order_of`, passed on,
  and its answer sent back.
- `launch/start.sh` checks the four nodes, starts a mover and an engine on each, and waits until rank 0 answers. On each node
  a process stays with the two: when one ends, so does the other, and both end when too little memory is free.
  `launch/stop.sh` tells that process on each node to stop. It holds the other end of the engine's standard input. So rank 0
  stops too if that process is killed. If the engine ends while requests are open, each gets an error, whatever the reason
  is (`Door::breaks`). The engine takes no signals: the ARM64 backend of Rattle doesn't have their calls.

Its settings are arguments, `--name value`, and `settings` reads them. Each has to be there, once: only the launcher has
defaults. It gives all ranks the same but for `--rank`, and the ranks compare what they have to share when they meet
(`links::agree`). ds41-fast reads more than 500 environment variables, and ignores one whose
name is mistyped.
