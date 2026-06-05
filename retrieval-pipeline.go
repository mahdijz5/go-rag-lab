package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"time"

	"github.com/qdrant/go-client/qdrant"
)

const (
	collectionName = "company_docs"
	ollamaEndpoint = "http://localhost:11434/api/embeddings"
	embeddingModel = "embeddinggemma"
)

type OllamaQueryRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
}

type OllamaQueryResponse struct {
	Embedding []float32 `json:"embedding"`
}

func main() {
	ctx := context.Background()

	// 1. Connect to local Qdrant instance
	client, err := qdrant.NewClient(&qdrant.Config{
		Host: "localhost",
		Port: 6334,
	})
	if err != nil {
		log.Fatalf("Failed to connect to Qdrant: %v", err)
	}
	defer client.Close()

	// 2. Define the user's natural language question
	query := "Did thomas throw himself backward?"
	fmt.Printf("User Query: %s\n\n", query)

	// 3. Convert query string into a vector using your local Ollama model
	fmt.Println("Generating search vector via local Ollama...")
	queryVector, err := getQueryEmbedding(query)
	if err != nil {
		log.Fatalf("Failed to generate embedding for query: %v", err)
	}
	limitVal := uint64(10)
	// 4. Query Qdrant for the Top 5 most contextually relevant chunks (k=5)
	fmt.Println("Searching Qdrant collection for matches...")
	searchResult, err := client.Query(ctx, &qdrant.QueryPoints{
		CollectionName: collectionName,
		Query:          qdrant.NewQueryDense(queryVector),
		Limit: &limitVal, // Equivalent to search_kwargs={"k": 5}
		WithPayload:    qdrant.NewWithPayload(true), // Ensure we retrieve text metadata
	})
	if err != nil {
		log.Fatalf("Qdrant search failed: %v", err)
	}

	// 5. Display returned context matches
	fmt.Println("\n--- Context ---")
	if len(searchResult) == 0 {
		fmt.Println("No relevant documents found inside the database matching that query.")
		return
	}

	for i, point := range searchResult {
		payload := point.Payload
		
		// Safely extract payload variables from Qdrant values map structure
		content := payload["page_content"].GetStringValue()
		source := payload["source"].GetStringValue()

		fmt.Printf("Document %d (Source: %s, Score/Similarity: %.4f):\n", i+1, source, point.Score)
		fmt.Printf("%s\n\n", content)
	}
}

// getQueryEmbedding hits your local Ollama instance to vector-encode the incoming query string
func getQueryEmbedding(prompt string) ([]float32, error) {
	reqBody, err := json.Marshal(OllamaQueryRequest{
		Model:  embeddingModel,
		Prompt: prompt,
	})
	if err != nil {
		return nil, err
	}

	httpClient := &http.Client{Timeout: 10 * time.Second}
	resp, err := httpClient.Post(ollamaEndpoint, "application/json", bytes.NewBuffer(reqBody))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ollama returned bad HTTP status: %s", resp.Status)
	}

	var embedResp OllamaQueryResponse
	if err := json.NewDecoder(resp.Body).Decode(&embedResp); err != nil {
		return nil, err
	}

	return embedResp.Embedding, nil
}