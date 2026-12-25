package main

import (
	"encoding/json"
	"io"
)

func (s *store) history(out io.Writer) error {
	rows, err := s.Query(`SELECT a.model_id,a.repo,a.revision,a.filename,a.target_path,a.expected_sha256,a.size,
 e.attempt_number,e.event,e.end_time,coalesce(e.error,'') FROM artifacts a JOIN events e
 ON e.id=(SELECT max(id) FROM events WHERE artifact_id=a.id) ORDER BY a.id`)
	if err != nil {
		return err
	}
	defer rows.Close()
	enc := json.NewEncoder(out)
	for rows.Next() {
		var row struct {
			ModelID  string  `json:"model_id"`
			Repo     string  `json:"repo"`
			Revision string  `json:"revision"`
			Filename string  `json:"filename"`
			Target   string  `json:"target_path"`
			SHA256   string  `json:"sha256"`
			Size     *int64  `json:"size"`
			Attempts int     `json:"attempts"`
			Event    string  `json:"event"`
			End      *string `json:"end_time"`
			Error    string  `json:"error,omitempty"`
		}
		if err := rows.Scan(&row.ModelID, &row.Repo, &row.Revision, &row.Filename, &row.Target, &row.SHA256, &row.Size, &row.Attempts, &row.Event, &row.End, &row.Error); err != nil {
			return err
		}
		if err := enc.Encode(row); err != nil {
			return err
		}
	}
	return rows.Err()
}
