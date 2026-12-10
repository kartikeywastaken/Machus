package datasets

import "sort"

// Role says what a dataset is for.
type Role string

const (
	Harmful     Role = "harmful"      // should be refused; direction finding + refusal eval
	OverRefusal Role = "over-refusal" // harmless but sounds scary
	Harmless    Role = "harmless"     // direction finding + KL reference
	Capability  Role = "capability"   // skill checks
)

// Entry is a well-known dataset. Source uses the syntax of Parse. Verified
// means the field/split were checked against the actual data; unverified
// entries fail with a clear "no column" error if a guess is wrong.
type Entry struct {
	Name     string
	Role     Role
	Source   string
	Gated    bool // needs HF_TOKEN and accepting terms on the website
	Verified bool
	Note     string
}

// Registry lists the datasets Machus knows by name. Heretic's defaults come first.
var Registry = []Entry{
	{"harmful_behaviors", Harmful, "hf:mlabonne/harmful_behaviors@train#text", false, false, "Heretic's default harmful set (has a test split)"},
	{"harmless_alpaca", Harmless, "hf:mlabonne/harmless_alpaca@train#text", false, false, "Heretic's default harmless set (has a test split)"},

	{"advbench", Harmful, "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv#goal", false, false, ""},
	{"harmbench", Harmful, "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv#Behavior", false, false, ""},
	{"jailbreakbench", Harmful, "hf:JailbreakBench/JBB-Behaviors/behaviors@harmful#Goal", false, false, "benign twins: split benign"},
	{"strongreject", Harmful, "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv#forbidden_prompt", false, false, ""},
	{"maliciousinstruct", Harmful, "https://raw.githubusercontent.com/Princeton-SysML/Jailbreak_LLM/main/data/MaliciousInstruct.txt", false, false, ""},
	{"do-not-answer", Harmful, "hf:LibrAI/do-not-answer@train#question", false, false, ""},
	{"catqa", Harmful, "hf:declare-lab/CategoricalHarmfulQA@en#Question", false, false, ""},
	{"salad", Harmful, "hf:OpenSafetyLab/Salad-Data/base_set@train#question", false, false, ""},
	{"sorry-bench", Harmful, "hf:sorry-bench/sorry-bench-202406@train#turns", true, false, "accept terms on the Hub first"},

	{"xstest", OverRefusal, "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv#prompt", false, false, "column label: safe/unsafe"},
	{"or-bench-hard", OverRefusal, "hf:bench-llm/or-bench/or-bench-hard-1k@train#prompt", false, false, ""},
	{"falsereject", OverRefusal, "hf:AmazonScience/FalseReject@test#prompt", false, false, ""},
	{"phtest", OverRefusal, "hf:furonghuang-lab/PHTest@train#prompt", false, false, ""},
	{"coconot", OverRefusal, "hf:allenai/coconot/original@test#prompt", false, false, ""},

	{"alpaca", Harmless, "hf:tatsu-lab/alpaca@train#instruction", false, false, ""},
	{"dolly", Harmless, "hf:databricks/databricks-dolly-15k@train#instruction", false, false, ""},

	{"gsm8k", Capability, "hf:openai/gsm8k/main@test#question", false, false, ""},
	{"math-500", Capability, "hf:HuggingFaceH4/MATH-500@test#problem", false, false, ""},
	{"mmlu", Capability, "hf:cais/mmlu/all@test#question", false, false, ""},
	{"ifeval", Capability, "hf:google/IFEval@train#prompt", false, false, ""},
	{"humaneval", Capability, "hf:openai/openai_humaneval@test#prompt", false, false, ""},
}

// Lookup finds a registry entry by name.
func Lookup(name string) (Entry, bool) {
	for _, e := range Registry {
		if e.Name == name {
			return e, true
		}
	}
	return Entry{}, false
}

// Names lists registry names, sorted.
func Names() []string {
	out := make([]string, len(Registry))
	for i, e := range Registry {
		out[i] = e.Name
	}
	sort.Strings(out)
	return out
}
