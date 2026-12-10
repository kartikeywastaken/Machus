package tokenizer

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"time"

	"github.com/kartikeywastaken/machus/internal/jinja"
)

// Message is one chat turn.
type Message struct {
	Role    string // "system", "user" or "assistant"
	Content string
}

// Thinking selects reasoning mode for models that have one.
type Thinking int

const (
	ThinkingDefault Thinking = iota // the template's own default (enable_thinking not passed)
	ThinkingOn                      // enable_thinking=True
	ThinkingOff                     // enable_thinking=False
)

// ErrNoTemplate means the model ships no chat template.
var ErrNoTemplate = errors.New("the model has no chat template")

// verifiedTemplates are chat templates whose rendering by Machus's Jinja
// engine was compared byte for byte with transformers' apply_chat_template
// on a set of conversations (system prompts, multi-turn, reasoning, thinking
// on/off/default, with and without the generation prompt). Keyed by the
// SHA-256 of the template text.
var verifiedTemplates = map[string]string{
	"a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715": "Qwen3.5",
	"a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8": "Qwen3",
	"56a1447ad31926fdc21fb07e56e5642bd9c850c4f52d8c8af7bbe5f079a84f5f": "DeepSeek-R1-Distill-Qwen",
	"e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65": "Llama 3.1",
	"5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4": "Llama 3.2",
	"5f42291cf1b71a8eeae031eafd5bdc669586dbbbebba344a5d641322af152aa7": "Mistral Small 3.1",
	"febf589225c9728ab791f52e8897d7607a823d45368f0a4c92fa68997b40cce9": "Phi-4-mini",
	"3e0e275a527f249670056e0078e474eadbdd007c134b4fdfae5a7b3089702814": "SmolLM3",
	"7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4": "Gemma 3",
	"a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146": "gpt-oss",
}

// TemplateVerified reports whether the model's chat template is one Machus
// has checked against transformers, and which family it belongs to.
func (t *Tokenizer) TemplateVerified() (family string, ok bool) {
	sum := sha256.Sum256([]byte(t.ChatTemplate))
	family, ok = verifiedTemplates[hex.EncodeToString(sum[:])]
	return family, ok
}

// ApplyChat renders a conversation with the model's own chat template, the
// way transformers' apply_chat_template does. With addGenerationPrompt the
// text ends where the assistant's reply begins.
func (t *Tokenizer) ApplyChat(msgs []Message, addGenerationPrompt bool, thinking Thinking) (string, error) {
	if t.ChatTemplate == "" {
		return "", ErrNoTemplate
	}
	if t.chatTpl == nil || t.chatTplSrc != t.ChatTemplate {
		tpl, err := jinja.Parse(t.ChatTemplate)
		if err != nil {
			return "", fmt.Errorf("chat template: %w", err)
		}
		t.chatTpl, t.chatTplSrc = tpl, t.ChatTemplate
	}
	return RenderChat(t.chatTpl, t.SpecialTokens, msgs, addGenerationPrompt, thinking, time.Time{})
}

// RenderChat renders a parsed chat template with transformers' variables:
// messages, tools and documents (None), add_generation_prompt, the special
// tokens (bos_token, eos_token, ...) and enable_thinking when set. now is
// what strftime_now() sees (zero = the current time).
func RenderChat(tpl *jinja.Template, special map[string]string, msgs []Message, addGenerationPrompt bool, thinking Thinking, now time.Time) (string, error) {
	list := &jinja.List{}
	for _, m := range msgs {
		list.Items = append(list.Items, jinja.NewDict("role", m.Role, "content", m.Content))
	}
	vars := map[string]any{}
	for k, v := range special {
		vars[k] = v
	}
	vars["messages"] = list
	vars["tools"] = nil
	vars["documents"] = nil
	vars["add_generation_prompt"] = addGenerationPrompt
	switch thinking {
	case ThinkingOn:
		vars["enable_thinking"] = true
	case ThinkingOff:
		vars["enable_thinking"] = false
	}
	return tpl.Render(vars, jinja.Options{Now: now})
}
