package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/qdrant/go-client/qdrant"
)

const (
	collectionName = "company_docs"
	ollamaBaseURL  = "http://localhost:11434"
	embedModel     = "embeddinggemma"
	chatModel      = "qwen3:4b"  
)

// Structural mappings for Ollama API JSON Payloads
type OllamaEmbedRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
}

type OllamaEmbedResponse struct {
	Embedding []float32 `json:"embedding"`
}

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type OllamaChatRequest struct {
	Model   string    `json:"model"`
	Messages []Message `json:"messages"`
	Stream  bool      `json:"stream"` // False means wait for full response
}

type OllamaChatResponse struct {
	Message Message `json:"message"`
}

func main() {
	ctx := context.Background()

	// 1. Connect to Qdrant Vector Store over gRPC
	client, err := qdrant.NewClient(&qdrant.Config{
		Host: "localhost",
		Port: 6334,
	})
	if err != nil {
		log.Fatalf("Failed to connect to Qdrant: %v", err)
	}
	defer client.Close()

	// 2. Define the target user question
	query := "Did thomas throw himself backward?"
	fmt.Printf("User Query: %s\n\n", query)

	// 3. Vectorize user query via local Ollama Embeddings
	queryVector, err := getOllamaEmbedding(query)
	if err != nil {
		log.Fatalf("Embedding generation failed: %v", err)
	}

	// 4. Retrieve context from Qdrant (Setting limit via safe variable pointer)
	limitK := uint64(5)
	searchResult, err := client.Query(ctx, &qdrant.QueryPoints{
		CollectionName: collectionName,
		Query:          qdrant.NewQueryDense(queryVector),
		Limit:          &limitK,
		WithPayload:    qdrant.NewWithPayload(true),
	})
	if err != nil {
		log.Fatalf("Vector search retrieval failed: %v", err)
	}

	// 5. Isolate matching text strings and print them out
	fmt.Println("--- Context ---")
	var retrievedTexts []string
	for i, point := range searchResult {
		content := point.Payload["page_content"].GetStringValue()
		source := point.Payload["source"].GetStringValue()
		
		retrievedTexts = append(retrievedTexts, fmt.Sprintf("- %s", content))
		fmt.Printf("Document %d (Source: %s):\n%s\n\n", i+1, source, content)
	}

	if len(retrievedTexts) == 0 {
		log.Println("⚠️ Warning: No context matches retrieved. LLM may lack data.")
	}

	// 6. Format context data into standard engineering text template string
	documentsContext := strings.Join(retrievedTexts, "\n")
	combinedInput := fmt.Sprintf(`Based on the following documents, please answer this question: %s

Documents:
%s

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."`, query, documentsContext)

	// 7. Invoke Local Chat LLM using System & Human Context messages
	fmt.Println("--- Generating Response ---")
	fmt.Println("Content only:")
	
	llmResponse, err := generateOllamaAnswer(combinedInput)
	if err != nil {
		log.Fatalf("LLM generation failed: %v", err)
	}

	fmt.Println(llmResponse)
}

// getOllamaEmbedding calls the embedding API endpoint
func getOllamaEmbedding(prompt string) ([]float32, error) {
	reqBody, _ := json.Marshal(OllamaEmbedRequest{
		Model:  embedModel,
		Prompt: prompt,
	})

	resp, err := http.Post(ollamaBaseURL+"/api/embeddings", "application/json", bytes.NewBuffer(reqBody))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	var embedResp OllamaEmbedResponse
	if err := json.NewDecoder(resp.Body).Decode(&embedResp); err != nil {
		return nil, err
	}
	return embedResp.Embedding, nil
}

// generateOllamaAnswer pushes our packed prompt to the Ollama /api/chat interface
func generateOllamaAnswer(promptContent string) (string, error) {
	// Replicating SystemMessage and HumanMessage logic using standard roles
	reqPayload := OllamaChatRequest{
		Model: chatModel,
		Stream: false,
		Messages: []Message{
			{Role: "system", Content: "You are a helpful assistant."},
			{Role: "user", Content: promptContent},
		},
	}

	reqBody, err := json.Marshal(reqPayload)
	if err != nil {
		return "", err
	}

	// Dynamic tasks like raw LLM text generation take longer, so we extend the client timeout window
	httpClient := &http.Client{Timeout: 60 * time.Second}
	resp, err := httpClient.Post(ollamaBaseURL+"/api/chat", "application/json", bytes.NewBuffer(reqBody))
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("ollama API error returned status: %s", resp.Status)
	}

	var chatResp OllamaChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&chatResp); err != nil {
		return "", err
	}

	return chatResp.Message.Content, nil
}