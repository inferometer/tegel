# Benchmark your PC: `tegel bench`

[Inferometer](https://inferometer.fyi), an open benchmark for inference engines, is the official place for Tegel benchmarks. Its site
compares runs from many cards, models and engines. Upload yours there and link it when you write about Tegel's speed: a run holds
the settings and the prompt lengths, without which a number says little. `tegel bench` makes and uploads one:

```sh
bin/tegel bench --model models/Qwen4-35B-A3B-UD-IQ4_XS.basalt
```

This starts a server of its own on a free port, waits until the model is loaded, runs the `inferometer` client against it, stops
the server and shows the result. Stop any other server first: both would share the card's memory. Give the options you serve
with, so that the numbers are yours: `--gpu`, `--gpu-mode`, `--max-context` and every other option of `tegel serve` and the engine.
`--config FILE` takes them from a [config file](configuration/index.md) with one model.

The default, Inferometer's `quick` profile, took 2 minutes after a 12 second start with Qwen4-35B-A3B on an RTX 3070. Slower cards
need more.

A server that runs already is measured with `bin/tegel bench --endpoint http://127.0.0.1:8080` and keeps running. Nothing else
should use it meanwhile.

## Options

<!-- flag rows: measure -->
| Option | Type, values | Default | What it does |
|---|---|---|---|
| `--profile` | `quick`, `standard`, `full` | `quick` | How much is measured. `standard` also asks questions about the quality of the answers, `full` more of them and longer contexts. |
| `--endpoint` | address | none: a server of its own | Measure the Tegel server that runs there, and leave it running. With a key: `--api-key-file FILE` or `--api-key KEY`. |
| `--out` | path | `tegel-bench-DATE-TIME.json` here | The result, a new `.json` file. The server's log and the client's other files stand beside it. |
| `--upload` | switch (`--no-upload`) | on in a terminal without `--yes` | After the run the client shows what it would send and asks. `--no-upload`: no question and no request to Inferometer's service. |
| `--yes` | switch | off | The client asks nothing and takes its own suggestions. The result stays here; with `--upload` too it is sent **without asking**. |
| `--fetch-client` | switch | off | Download the client, or a newer release of Tegel's own copy, without asking. For scripts. |

The exit code is 0 only for a complete run. A run with missing tests, a server that did not start or a failed client gives 1, wrong
options 2, Ctrl+C 130. After Ctrl+C the server is stopped too.

## Upload

In a terminal the client shows the result after the run, with everything it would send, and asks whether to upload it. Tegel's own
server has ended by then. Only `y` or
`yes` sends it; Enter alone does not. Before the run it asks Inferometer's service for a challenge, a random number that picks some of
the questions; the site marks a run without one as unchallenged. That request holds nothing about you or your PC.

With `--no-upload` nothing is asked of that service and the same preview is shown. The last lines then name the command that
uploads the run later. Without a terminal, or with `--yes`, a run stays here too unless you give `--upload`.

What a run holds: the measured speeds, the answers to the benchmark's own questions, the hardware (cards, CPU, RAM, operating
system), the time of the run with your time zone, the model, its file name and its quantization, Tegel's version and commit, and the
start command. Tegel gives the client the start command without anything private: paths are cut to the name of the model file, and
a host, an alias, a folder or another free text becomes a word such as `DIR`. Keys are left out. The site's own rules are in
[Inferometer's README](https://github.com/inferometer/inferometer#privacy), with how to delete a run.

The client asks for what the model file does not say, often the base model. The quantization comes from the model's name: correct
it there if the name is wrong.

## The client

`inferometer` is a separate program. Tegel uses, in this order:

1. your own, in the `PATH` or beside `bin/tegel`; Tegel never changes it
2. its own copy, the newest of those it downloaded (`~/.cache/basalt/inferometer/`) and the one in a release archive
   (`bin/inferometer-VERSION/`)
3. a download, after one question. It comes from the [project's releases](https://github.com/inferometer/inferometer/releases) and is
   checked against their checksum file.

When Tegel uses its own copy it looks for a newer release first and offers it with the same question. Without a terminal it
neither looks nor downloads, unless `--fetch-client` allows it. By hand: <https://inferometer.fyi/download/>.

### Without `tegel bench`

The client alone measures any server that runs, Tegel's too:

```sh
inferometer run --endpoint http://127.0.0.1:8080 --profile quick --upload
```

It shows what it would send and asks before it uploads. `--engine-cmd` takes the server's start command, which the client cannot see
by itself; `tegel bench` fills it in for you. With an API key: `--engine-api-key KEY`.

## `basalt-bench`

`bin/basalt-bench` is the developers' tool for comparing two builds ([its options](configuration/diagnostics.md)). Its `--community`
option writes a row for the table of Basalt, the project Tegel is built on, for RTX 50 cards; Tegel's runs do not go there.
